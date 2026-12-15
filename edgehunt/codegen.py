"""Stage 3a: Claude turns a proposed idea into a strategy file.

The generated file contains only TIMEFRAME, GRID and signal(df, **params). It is
checked before it is ever trusted:

1. Static checks: only numpy / pandas / math imports; no file, network, process
   or dynamic-code access (open, exec, eval, os, sys, subprocess, ...).
2. GRID must use exactly the idea's parameter names and values, fixed before any
   result was seen (no sneaking in extra knobs), and at most 3 parameters.
3. It must run on synthetic data for every corner of the grid and return a
   finite position series in [-1, 1] with the right index.
4. It must pass the look-ahead check on synthetic data (the evaluator repeats it
   on real data).

If a check fails, Claude gets the error and one more attempt.
"""
from __future__ import annotations

import ast
import json
import textwrap
import types

import numpy as np
import pandas as pd

from .auxdata import COLUMNS_DOC
from .backtest import LookaheadError, check_no_lookahead, expand_grid
from .extract import DEFAULT_MODEL, call_claude

SUPPORTED_TIMEFRAMES = ("1h", "4h", "1d", "1w")
ALLOWED_IMPORTS = {"numpy", "pandas", "math"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
                "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit"}
BANNED_ATTRS = {"read_csv", "read_parquet", "read_pickle", "read_sql", "to_csv", "to_pickle",
                "system", "popen", "load", "save", "savetxt", "loadtxt", "fromfile", "tofile"}

DATA_SPEC = f"""The signal function receives `df`, a pandas DataFrame of XAUUSD (spot gold) bars,
sorted by time, with a DatetimeIndex (UTC). Columns:
  open, high, low, close   gold prices in USD per ounce (bid)
For TIMEFRAME "1d" or "1w" only, these extra columns are also present (NaN before a series
starts; all already lagged so that the value on a row was public at that row's close):
{COLUMNS_DOC}

Bar conventions:
  "1h", "4h": intraday bars labelled by their start time, 24h market with a daily break
              17:00-18:00 New York time and weekends closed.
  "1d":       one row per trading day; the row's close is the 17:00 New York close; the index
              is the date of that close (00:00 UTC on that date).
  "1w":       Friday-close weekly bars built from the daily bars.

The function returns target positions indexed exactly like df, either:
  - a pandas Series in [-1, 1] for gold (1 = fully long gold, -1 = fully short, 0 = flat), or
  - for TIMEFRAME "1d"/"1w" only, a pandas DataFrame with columns "gold" and/or "silver", each in
    [-1, 1], for rules that hold silver as well (e.g. a gold/silver spread: long gold 1, short
    silver b). Each unit of position is 100% of capital in that metal; returns are summed across
    legs. Silver costs about $0.03 per ounce round trip. The position decided at row t is held
from the close of row t to the close of row t+1: the backtester does that shift. Do not shift
the output yourself. The row-t decision may use data up to and including row t only.

Trading costs (about $0.30 per ounce round trip) are charged on every change in position.
Return NaN-free output (fill NaN with 0, i.e. flat, during warm-up)."""

CODEGEN_SYSTEM = f"""You write the signal code for one trading hypothesis, exactly as specified, so it can
be tested fairly. You are not trying to make it profitable; you are implementing the rule as written.

{DATA_SPEC}

Write a complete Python module containing exactly:
- a docstring summarising the rule and naming the paper
- TIMEFRAME: one of {SUPPORTED_TIMEFRAMES}
- GRID: dict mapping each of the idea's parameter names to the idea's listed values, unchanged
- def signal(df, <one keyword argument per GRID key>) -> pd.Series

Rules:
- Imports: only numpy as np, pandas as pd, and math. No file, network or system access.
- Purely causal: rolling windows, .shift(1) for anything that must exclude the current row,
  no centred windows, no full-sample statistics (mean/std/quantiles over the whole df), no
  .shift(-k), no bfill.
- Vectorised pandas/numpy; it must run on 100,000 rows in a few seconds.
- If the idea needs data not listed above, or a position in anything other than gold or silver,
  set supported=false and explain in `notes`; still return your best code.
- Where the idea's rule leaves a detail open, choose the simplest sensible option and list it in
  `deviations`. Do not add parameters, filters or exits the idea does not describe."""

CODEGEN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["supported", "code", "deviations", "notes"],
    "properties": {
        "supported": {"type": "boolean"},
        "code": {"type": "string", "description": "the complete Python module"},
        "deviations": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
    },
}


class CodegenError(Exception):
    pass


# ----------------------------------------------------------------------------- checks

def static_check(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise CodegenError(f"syntax error: {e}") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise CodegenError(f"import of '{a.name}' not allowed")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                raise CodegenError(f"import from '{node.module}' not allowed")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise CodegenError(f"use of '{node.id}' not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS or node.attr.startswith("__"):
                raise CodegenError(f"use of '.{node.attr}' not allowed")
    names = {n.targets[0].id for n in tree.body if isinstance(n, ast.Assign)
             and isinstance(n.targets[0], ast.Name)}
    funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for need in ("TIMEFRAME", "GRID"):
        if need not in names:
            raise CodegenError(f"module must define {need}")
    if "signal" not in funcs:
        raise CodegenError("module must define signal(df, ...)")


def load_module(code: str, name: str = "generated") -> types.ModuleType:
    static_check(code)
    mod = types.ModuleType(name)
    exec(compile(code, name, "exec"), mod.__dict__)   # only after static_check passed
    return mod


def synthetic_multi(timeframe: str, n: int = 1200, seed: int = 0, markets: list | None = None,
                    carry: bool = False) -> pd.DataFrame:
    """Random-walk indices for every market in a wide universe, plus macro (and carry) columns."""
    from .universe import MULTI_MARKETS
    MULTI_MARKETS = markets or MULTI_MARKETS
    rng = np.random.default_rng(seed)
    freq = {"1d": "B", "1w": "W-FRI"}[timeframe]
    idx = pd.date_range("2012-01-02", periods=n, freq=freq, tz="UTC")
    cols = {}
    for i, m in enumerate(MULTI_MARKETS):
        v = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        v[: (i % 4) * 40] = np.nan                       # some markets start late
        cols[m] = v
    if carry:
        for m in MULTI_MARKETS:
            cols[f"{m}_carry"] = 0.02 * np.sin(np.arange(n) / 50 + len(m)) + rng.normal(0, 0.01, n)
    if carry:                                         # long universe: COT positioning per market
        from .longaux import COT_MARKETS
        for m in COT_MARKETS:
            if m in MULTI_MARKETS:
                spec = np.clip(0.3 * np.sin(np.arange(n) / 30 + len(m)) + rng.normal(0, 0.05, n), -1, 1)
                cols[f"{m}_cot_spec"] = spec
                cols[f"{m}_cot_comm"] = np.clip(-spec + rng.normal(0, 0.05, n), -1, 1)
                cols[f"{m}_cot_small"] = np.clip(rng.normal(0, 0.05, n), -1, 1)
                cols[f"{m}_cot_oi"] = 1e5 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        cols["unemployment"] = 6 + np.cumsum(rng.normal(0, 0.05, n))
        cols["aaa_yield"] = 6 + np.cumsum(rng.normal(0, 0.02, n))
        cols["baa_yield"] = cols["aaa_yield"] + 1 + np.abs(np.cumsum(rng.normal(0, 0.01, n)))
        cols["credit_spread"] = cols["baa_yield"] - cols["aaa_yield"]
    df = pd.DataFrame(cols, index=idx)
    for c in ("real_yield_10y", "breakeven_10y", "ust10y", "ust2y", "tbill3m", "fed_funds", "ads",
              "cot_mm_net", "cot_pm_net", "cot_swap_net", "cot_small_net"):
        df[c] = 1.0 + np.cumsum(rng.normal(0, 0.02, n))
    for c, b in (("dollar_broad", 110), ("vix", 18), ("gvz", 16), ("cpi", 250), ("cot_oi", 4e5)):
        df[c] = b * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return df


def synthetic_bars(timeframe: str, n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Random-walk gold-like bars with every column a strategy may use."""
    rng = np.random.default_rng(seed)
    freq = {"1h": "h", "4h": "4h", "1d": "B", "1w": "W-FRI"}[timeframe]
    idx = pd.date_range("2015-01-02", periods=n, freq=freq, tz="UTC")
    c = 1500 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002,
                       "low": np.minimum(o, c) * 0.998, "close": c}, index=idx)
    if timeframe in ("1d", "1w"):
        from .auxdata import FRED, REALTIME, SAME_DAY
        for col in list(SAME_DAY) + list(FRED) + list(REALTIME):
            price_like = {"silver_close": 20, "vix": 18, "gvz": 16, "dollar_broad": 110}
            if col in price_like:       # strictly positive
                df[col] = price_like[col] * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
            else:                       # rates, ADS: can be negative
                df[col] = 2.0 + np.cumsum(rng.normal(0, 0.02, n))
        df.iloc[:30, 4:] = np.nan          # series that start late
    return df


def behaviour_check(mod: types.ModuleType, idea: dict, universe=None) -> None:
    tf = getattr(mod, "TIMEFRAME", None)
    allowed_tf = universe.timeframes if universe is not None else SUPPORTED_TIMEFRAMES
    if tf not in allowed_tf:
        raise CodegenError(f"TIMEFRAME {tf!r} not in {allowed_tf}")
    grid = getattr(mod, "GRID")
    if not isinstance(grid, dict) or not grid:
        raise CodegenError("GRID must be a non-empty dict")
    want = {p["name"]: [float(v) for v in p["values"]] for p in idea["parameters"]}
    got = {k: [float(v) for v in vals] for k, vals in grid.items()}
    if set(got) != set(want):
        raise CodegenError(f"GRID keys {sorted(got)} must equal the idea's parameters {sorted(want)}")
    for k in want:
        if sorted(got[k]) != sorted(want[k]):
            raise CodegenError(f"GRID['{k}'] = {grid[k]} but the idea fixed {want[k]}")
    if len(grid) > 4:
        raise CodegenError("more than 4 parameters")

    multi = universe is not None and universe.name != "gold"
    if multi and getattr(universe, "synthetic", None):
        df = universe.synthetic(tf)
    else:
        df = (synthetic_multi(tf, markets=list(universe.assets_map), carry=universe.name == "long")
              if multi else synthetic_bars(tf))
    configs, _ = expand_grid(grid)
    corners = [configs[0], configs[-1], configs[len(configs) // 2]]
    for cfg in corners:
        try:
            out = mod.signal(df.copy(), **cfg)
        except Exception as e:
            raise CodegenError(f"signal{cfg} raised {type(e).__name__}: {e}") from None
        if multi:
            if not isinstance(out, pd.DataFrame):
                raise CodegenError("multi-market signals must return a DataFrame of positions")
            bad = [c for c in out.columns if c not in universe.assets_map]
            if bad or not len(out.columns):
                raise CodegenError(f"position columns must be market names; unknown: {bad[:5]}")
        elif isinstance(out, pd.DataFrame):
            if tf not in ("1d", "1w"):
                raise CodegenError("multi-asset (DataFrame) output is only allowed for 1d/1w")
            bad = [c for c in out.columns if c not in ("gold", "silver")]
            if bad or not len(out.columns):
                raise CodegenError(f"DataFrame columns must be 'gold' and/or 'silver', got {list(out.columns)}")
        elif not isinstance(out, pd.Series):
            raise CodegenError(f"signal must return a pandas Series or DataFrame, got {type(out).__name__}")
        if not out.index.equals(df.index):
            raise CodegenError("returned positions must have exactly df's index")
        v = out.astype(float).to_numpy()
        if not np.isfinite(v).all():
            raise CodegenError(f"signal{cfg} returned NaN/inf ({(~np.isfinite(v)).sum()} rows)")
        cap = universe.max_abs if universe is not None else 1.0
        if (np.abs(v) > cap + 1e-9).any():
            raise CodegenError(f"positions must be within [-{cap:g}, {cap:g}]; max |pos| = {np.abs(v).max():.3f}")
        try:
            check_no_lookahead(df, mod.signal, cfg,
                               assets_map=universe.assets_map if universe is not None else None)
        except LookaheadError as e:
            raise CodegenError(f"look-ahead: {e}") from None
    if all(np.allclose(np.nan_to_num(np.asarray(mod.signal(df.copy(), **c), dtype=float)), 0)
           for c in corners):
        raise CodegenError("signal is flat (all zeros) for every tested config on synthetic data")


# ----------------------------------------------------------------------------- spec check

SPEC_CHECK_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["matches", "differences"],
    "properties": {
        "matches": {"type": "boolean", "description": "true if the code trades the rule as the spec describes"},
        "differences": {"type": "array", "items": {"type": "string"},
                        "description": "each place the code would trade differently from the spec; empty if none"},
    },
}

SPEC_CHECK_SYSTEM = """You review trading-strategy code against the written rule it is meant to implement.
You did not write the code. Look only for differences that would change the positions held:
- the sign or direction of a position (long where the rule says short, a flipped spread)
- what is computed and from which data column; units of lookbacks (days vs bars vs weeks)
- when a decision is made and how long a position is held; entry and exit conditions
- which markets are traded; how positions are sized and scaled
- a condition, filter or exit in the rule that the code leaves out, or one the code adds
Do NOT report: style, speed, variable names, defaults the rule leaves open and the code's
`deviations` list already records, warm-up handling, or the one-bar shift (the backtester shifts).
If the code trades the rule as written, return matches=true and no differences."""


def spec_check(client, idea: dict, code: str, deviations: list, model: str = DEFAULT_MODEL) -> tuple[bool, list]:
    """Independent check (a fresh Claude call) that the code implements the idea's rule.
    Added 19 Nov 2026: before this, nothing checked that generated code meant what the spec said."""
    prompt = (idea_prompt(idea) + "\n\nCODE TO REVIEW:\n```python\n" + code + "\n```\n"
              "Choices the author recorded where the rule was open:\n" +
              ("\n".join(f"- {d}" for d in deviations) or "- none"))
    out = call_claude(client, prompt, model, max_tokens=2000, system=SPEC_CHECK_SYSTEM, schema=SPEC_CHECK_SCHEMA)
    diffs = [str(d) for d in out.get("differences", []) if str(d).strip()]
    return bool(out.get("matches")) and not diffs, diffs


# ----------------------------------------------------------------------------- generation

def idea_prompt(idea: dict) -> str:
    keep = {k: idea[k] for k in ("name", "family", "timeframe", "direction", "signal_rule",
                                 "parameters", "holding_period", "lookahead_risks", "data_needed")}
    return ("Implement this hypothesis.\n\n" + json.dumps(keep, indent=2) +
            f"\n\nPaper: {idea.get('paper_title', '')} ({idea.get('source', '')})")


def codegen_system(universe=None) -> str:
    if universe is None or universe.name == "gold":
        return CODEGEN_SYSTEM
    return CODEGEN_SYSTEM.replace(DATA_SPEC, universe.data_spec).replace(
        "- def signal(df, <one keyword argument per GRID key>) -> pd.Series",
        "- def signal(df, <one keyword argument per GRID key>) -> pd.DataFrame (one column per "
        "market traded)").replace(
        f"- TIMEFRAME: one of {SUPPORTED_TIMEFRAMES}", f"- TIMEFRAME: one of {universe.timeframes}").replace(
        """- If the idea needs data not listed above, or a position in anything other than gold or silver,
  set supported=false and explain in `notes`; still return your best code.""",
        """- If the idea needs data not listed above, or positions in markets not listed above, set
  supported=false and explain in `notes`; still return your best code.""")


def generate(client, idea: dict, model: str = DEFAULT_MODEL, attempts: int = 3,
             verbose: bool = True, universe=None, feedback: dict | None = None,
             check_spec: bool = True) -> dict:
    """Returns {'ok', 'supported', 'code', 'deviations', 'notes', 'error'}.
    `feedback` = {'error', 'code'} from a look-ahead failure on real data (no result was seen):
    Claude gets the error and its earlier code and writes the file again."""
    prompt = idea_prompt(idea)
    if feedback:
        prompt += ("\n\nYour previous code passed the checks on synthetic data but failed the "
                   "look-ahead check on the real data:\n" + feedback["error"] +
                   "\n\nPrevious code:\n```python\n" + feedback["code"] + "\n```\n"
                   "Find the cause and fix it. The usual cause is a decision placed on 'the last row "
                   "of a week / month / session': that row changes when more data arrives. Decide on "
                   "rows identified by their own values, or on the first row of a new period.")
    system = codegen_system(universe)
    last = None
    for attempt in range(1, attempts + 1):
        out = call_claude(client, prompt, model, max_tokens=8000,
                          system=system, schema=CODEGEN_SCHEMA)
        if not out["supported"]:
            return {"ok": False, "supported": False, **out, "error": out["notes"]}
        try:
            mod = load_module(out["code"])
            behaviour_check(mod, idea, universe)
        except CodegenError as e:
            last = str(e)
            if verbose:
                print(f"    attempt {attempt}: rejected generated code: {last}")
            prompt = (idea_prompt(idea) + "\n\nYour previous code failed this check:\n" + last +
                      "\n\nPrevious code:\n```python\n" + out["code"] + "\n```\nFix it.")
            continue
        if not check_spec:
            return {"ok": True, "supported": True, **out, "error": "", "mismatch": False}
        ok, diffs = spec_check(client, idea, out["code"], out.get("deviations", []), model)
        if ok:
            return {"ok": True, "supported": True, **out, "error": "", "mismatch": False}
        last = "code differs from the rule: " + "; ".join(diffs)
        if verbose:
            print(f"    attempt {attempt}: independent review found differences: {'; '.join(diffs)[:200]}")
        prompt = (idea_prompt(idea) + "\n\nAn independent reviewer compared your previous code with the rule "
                  "and found these differences:\n" + "\n".join(f"- {d}" for d in diffs) +
                  "\n\nPrevious code:\n```python\n" + out["code"] + "\n```\n"
                  "Fix each one so the code trades the rule as written. If you believe a point is wrong, "
                  "keep your code and explain why in `notes`.")
    mismatch = last is not None and last.startswith("code differs from the rule")
    return {"ok": False, "supported": True, "code": out["code"], "deviations": out["deviations"],
            "notes": out["notes"], "error": last, "mismatch": mismatch}


def file_header(idea_id: int, idea: dict, result: dict) -> str:
    dev = "\n".join(f"  - {d}" for d in result["deviations"]) or "  - none"
    return textwrap.dedent(f'''\
        # idea #{idea_id}: generated by Claude from the idea spec, before any results were seen.
        # Checked: allowed imports only, GRID equals the idea's fixed parameters, runs on every
        # grid corner, positions finite and within [-1, 1], no look-ahead on synthetic data.
        # Choices made where the rule was open:
        ''') + "\n".join("# " + line for line in dev.splitlines()) + "\n\n"
