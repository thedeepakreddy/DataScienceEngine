"""DSS Live: watching one number in a customer's database.

A watch is a small spec (table, time column, bucket, measure, filters, a few
dimensions). The engine turns it into one read-only aggregate query, judges
only finished buckets, and returns facts: the actual value, what was expected,
the normal band, the change, a robust z-score and, when it can, which values
of a dimension explain the move. The app decides severity and writes the
words; every number here comes from the database and this code.

Buckets are in UTC. Nothing is cached between checks: each one reads the
lookback window again (aggregated in the database, so few rows come back).
"""
from __future__ import annotations

import re
import warnings
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from statsmodels.tsa.seasonal import STL

from ..core import EngineError
from ..dbconn import read_only
from ..registry import capability
from . import data_connectors as dc

BUCKETS = {"5m": 300, "15m": 900, "1h": 3600, "1d": 86400}
SEASON = {"5m": 288, "15m": 96, "1h": 24, "1d": 7}
THRESHOLD = 4.0          # band width in robust z units
LEARNING_ALERT_Z = 8.0   # while learning, only a move this large counts
MAX_DIM_VALUES = 200
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_$ ]{0,62}$")


def _ident(name: str) -> str:
    if not _IDENT.match(name):
        raise EngineError(f"“{name}” isn't a column or table name the watcher accepts.")
    return name


class Filter(BaseModel):
    column: str
    op: Literal["=", "!=", ">", ">=", "<", "<=", "in", "not_in", "is_null", "not_null"]
    value: Any = None

    @field_validator("column")
    @classmethod
    def _c(cls, v):
        return _ident(v)


class Measure(BaseModel):
    agg: Literal["count", "sum", "avg", "min", "max", "count_distinct"]
    column: str | None = None

    @field_validator("column")
    @classmethod
    def _col(cls, v):
        return None if v is None else _ident(v)


class Source(BaseModel):
    table: str = Field(..., max_length=130)

    @field_validator("table")
    @classmethod
    def _table(cls, v):
        parts = v.split(".")
        if len(parts) > 2:
            raise EngineError("Name the table as table or schema.table.")
        for p in parts:
            _ident(p)
        return v


class WatchSpec(BaseModel):
    v: Literal[1] = 1
    source: Source
    time_column: str
    bucket: Literal["5m", "15m", "1h", "1d"] = "1h"
    measure: Measure
    filters: list[Filter] = Field(default_factory=list, max_length=10)
    dimensions: list[str] = Field(default_factory=list, max_length=3)
    lookback_days: int = Field(28, ge=7, le=400)

    @field_validator("time_column")
    @classmethod
    def _t(cls, v):
        return _ident(v)

    @field_validator("dimensions")
    @classmethod
    def _d(cls, v):
        return [_ident(x) for x in v]


class WatchParams(BaseModel):
    engine: Literal["postgresql", "mysql"]
    host: str = Field(..., min_length=1, max_length=253)
    port: int | None = Field(None, ge=1, le=65535)
    database: str = Field(..., min_length=1, max_length=128)
    user: str = Field(..., min_length=1, max_length=128)
    password: str = Field("", max_length=1024)
    ssl_mode: Literal["prefer", "require", "verify-full", "disable"] = "prefer"
    spec: WatchSpec
    now: str | None = Field(None, max_length=40, description="Judge as of this ISO moment (UTC). Defaults to now; for tests.")


# ---- SQL -------------------------------------------------------------------------------------------

def _q(engine: str, name: str) -> str:
    return ".".join((f'"{p}"' if engine == "postgresql" else f"`{p}`") for p in name.split("."))


def _agg_sql(engine: str, m: Measure) -> str:
    if m.agg == "count":
        return "COUNT(*)"
    if not m.column:
        raise EngineError("This measure needs a column.")
    col = _q(engine, m.column)
    if m.agg == "count_distinct":
        return f"COUNT(DISTINCT {col})"
    return f"{m.agg.upper()}({col})"


def _bucket_sql(engine: str, tcol: str, secs: int) -> str:
    if engine == "postgresql":
        return f"date_bin(make_interval(secs => {secs}), {tcol}::timestamp, timestamp '2000-01-01')"
    return f"FROM_UNIXTIME(FLOOR(UNIX_TIMESTAMP({tcol}) / {secs}) * {secs})"


def _filter_sql(engine: str, filters: list[Filter], params: dict[str, Any], prefix: str = "f") -> list[str]:
    """Each filter as SQL with its values as bound parameters (never pasted into the text)."""
    parts = []
    for i, f in enumerate(filters):
        col = _q(engine, f.column)
        if f.op == "is_null":
            parts.append(f"{col} IS NULL")
        elif f.op == "not_null":
            parts.append(f"{col} IS NOT NULL")
        elif f.op in ("in", "not_in"):
            vals = f.value if isinstance(f.value, list) else [f.value]
            if not vals or len(vals) > 100:
                raise EngineError("A list filter needs 1 to 100 values.")
            names = []
            for j, v in enumerate(vals):
                params[f"{prefix}{i}_{j}"] = v
                names.append(f":{prefix}{i}_{j}")
            parts.append(f"{col} {'IN' if f.op == 'in' else 'NOT IN'} ({', '.join(names)})")
        else:
            params[f"{prefix}{i}"] = f.value
            parts.append(f"{col} {f.op} :{prefix}{i}")
    return parts


def _where(engine: str, spec: WatchSpec, params: dict[str, Any]) -> str:
    tcol = _q(engine, spec.time_column)
    return " AND ".join([f"{tcol} >= :w_start", f"{tcol} < :w_end", *_filter_sql(engine, spec.filters, params)])


def _queries(p: WatchParams, start: datetime, end: datetime) -> list[tuple[str | None, str, dict[str, Any]]]:
    """One query for the total, one per dimension. Each returns (bucket, [dim value,] value)."""
    s, e = p.engine, p.spec
    params: dict[str, Any] = {"w_start": start.replace(tzinfo=None), "w_end": end.replace(tzinfo=None)}
    where = _where(s, e, params)
    b = _bucket_sql(s, _q(s, e.time_column), BUCKETS[e.bucket])
    agg = _agg_sql(s, e.measure)
    table = _q(s, e.source.table)
    out: list[tuple[str | None, str, dict[str, Any]]] = [
        (None, f"SELECT {b} AS b, {agg} AS v FROM {table} WHERE {where} GROUP BY 1 ORDER BY 1", params)]
    if e.measure.agg in ("count", "sum"):   # only additive measures can be split into parts
        for d in e.dimensions:
            out.append((d, f"SELECT {b} AS b, {_q(s, d)} AS d, {agg} AS v FROM {table} WHERE {where} GROUP BY 1, 2", params))
    return out


def _run_sql(p: WatchParams, queries) -> list[tuple[str | None, list[tuple]]]:
    from sqlalchemy import text

    results = []
    with read_only(p.engine, p.host, p.port, p.database, p.user, p.password, p.ssl_mode, timeout_ms=30_000, utc=True) as conn:
        for dim, sql, params in queries:
            results.append((dim, [tuple(r) for r in conn.execute(text(sql), params).all()]))
    return results


# ---- judging ---------------------------------------------------------------------------------------

def _window(p: WatchParams) -> tuple[datetime, datetime]:
    now = (pd.Timestamp(p.now).to_pydatetime() if p.now else datetime.now(timezone.utc))
    now = (now if now.tzinfo else now.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    secs = BUCKETS[p.spec.bucket]
    end_ts = int(now.timestamp()) // secs * secs          # end of the last finished bucket
    end = datetime.fromtimestamp(end_ts, timezone.utc)
    start = datetime.fromtimestamp(end_ts - p.spec.lookback_days * 86400 // secs * secs, timezone.utc)
    return start, end


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _series(rows, start, end, secs, additive: bool) -> pd.Series:
    idx = pd.date_range(start, end - timedelta(seconds=secs), freq=f"{secs}s", tz="UTC")
    s = pd.Series({_ts(b): (float(v) if v is not None else np.nan) for b, v in rows}, dtype=float).reindex(idx)
    return s.fillna(0.0) if additive else s


def _expected(s: pd.Series, m: int) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Expected values, residual median and robust scale.

    The history is fitted with outliers masked and refitted (as ts.anomalies). The judged buckets
    (the last two) never shape the fit: they are forecast from the same slot one season earlier
    plus the latest trend, so a sudden drop can't pull its own baseline down.
    """
    k = 2 if len(s) > 4 else 0
    hist = s.iloc[: len(s) - k] if k else s
    n = len(hist)
    flags = np.zeros(n, bool)
    exp_h = hist.to_numpy()
    tail = np.full(k, np.nan)
    med, scale = 0.0, 1.0
    level = abs(float(np.nanmedian(s.to_numpy()))) if s.notna().any() else 0.0
    for _ in range(6):
        y = hist.copy()
        y[flags] = np.nan
        y = y.interpolate(limit_direction="both")
        if y.isna().all():
            break
        if m > 1 and n >= 2 * m + 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = STL(y, period=m, seasonal=13 if m >= 4 else 7).fit()
            exp_h = (fit.seasonal + fit.trend).to_numpy()
            seas, trend = fit.seasonal.to_numpy(), float(fit.trend.iloc[-1])
            tail = np.array([seas[n + j - m] + trend for j in range(k)])
        else:
            exp_h = y.rolling(7, center=True, min_periods=1).median().to_numpy()
            tail = np.repeat(float(y.iloc[-7:].median()), k)
        resid = hist.to_numpy() - exp_h
        ok = ~flags & ~np.isnan(resid)
        clean = resid[ok]
        if not len(clean):
            break
        med = float(np.median(clean))
        mad = float(np.median(np.abs(clean - med)) * 1.4826)
        # Floor: a perfectly regular series must not turn a rounding wobble into an alert.
        scale = max(mad, 0.01 * level, 1e-9) if (mad or level) else (float(np.std(clean)) or 1.0)
        new = np.nan_to_num(np.abs((resid - med) / scale), nan=0.0) > THRESHOLD
        if (new == flags).all():
            break
        flags = new
    return np.concatenate([exp_h, tail]), med, scale, flags


def _attribution(dim: str, rows, start, end, secs, m: int, gap: float) -> dict[str, Any]:
    if not rows or gap == 0:
        return {"dimension": dim, "spread": True, "values": []}
    df = pd.DataFrame(rows, columns=["b", "d", "v"])
    df["b"] = df["b"].map(_ts)
    df["d"] = df["d"].map(lambda x: "(empty)" if x is None else str(x))
    df["v"] = df["v"].astype(float)
    top = df.groupby("d")["v"].sum().abs().nlargest(MAX_DIM_VALUES).index
    df.loc[~df["d"].isin(top), "d"] = "(other)"
    wide = df.pivot_table(index="b", columns="d", values="v", aggfunc="sum")
    idx = pd.date_range(start, end - timedelta(seconds=secs), freq=f"{secs}s", tz="UTC")
    wide = wide.reindex(idx).fillna(0.0)
    last = wide.iloc[-1]
    hist = wide.iloc[:-1]
    if m > 1 and len(hist) >= m:
        same = hist.iloc[::-1].iloc[m - 1::m].iloc[:4]   # the same slot in earlier seasons
    else:
        same = hist.iloc[-8:]
    base = same.median() if len(same) else hist.median()
    delta = (last - base).sort_values(key=lambda x: -x * np.sign(gap))
    total = float(abs(gap))
    picked, covered = [], 0.0
    for name, dv in delta.items():
        if np.sign(dv) != np.sign(gap) or covered >= 0.5 * total:
            break
        picked.append({"value": name, "actual": float(last[name]), "expected": float(base[name]),
                       "share": round(float(abs(dv)) / total, 4)})
        covered += abs(float(dv))
        if len(picked) == 3:
            break
    spread = not picked or picked[0]["share"] < 0.3
    return {"dimension": dim, "spread": spread, "values": [] if spread else picked}


def _judge(p: WatchParams, results, start, end) -> dict[str, Any]:
    e = p.spec
    secs, additive = BUCKETS[e.bucket], e.measure.agg in ("count", "sum")
    total_rows = results[0][1]
    s = _series(total_rows, start, end, secs, additive)
    m = SEASON[e.bucket]
    observed = s.dropna()
    first = _ts(total_rows[0][0]) if total_rows else None
    history_days = round((end - first).total_seconds() / 86400, 2) if first is not None else 0.0
    rows_read = sum(len(r) for _, r in results)
    base = {"metric": e.measure.agg, "bucket": e.bucket, "bucket_end": end.isoformat().replace("+00:00", "Z"),
            "history_days": history_days, "rows_read": rows_read}
    if additive and first is not None:   # don't count empty time before the data began as zeros
        s = s[s.index >= first.floor(f"{secs}s")]
    if observed.empty or not total_rows:
        return {**base, "state": "no_data", "actual": None, "expected": None, "lower": None, "upper": None,
                "change_pct": None, "z": None, "direction": None, "recent": [], "top": [], "series": []}
    expected, med, scale, _ = _expected(s, m)
    z = (s.to_numpy() - expected - med) / scale
    learning = len(s) < 2 * m + 2
    actual = s.iloc[-1]
    if np.isnan(actual):
        state = "no_data"
    elif learning:
        state = "learning"
    else:
        state = "ok"
    exp_last = float(expected[-1] + med)
    z_last = None if np.isnan(actual) else float(z[-1])
    change = None
    if not np.isnan(actual) and abs(exp_last) > 1e-9:
        change = round((float(actual) - exp_last) / abs(exp_last) * 100, 2)
    direction = None if z_last is None else ("up" if z_last > 0 else "down" if z_last < 0 else "flat")
    limit = LEARNING_ALERT_Z if learning else THRESHOLD
    recent = [{"bucket_start": t.isoformat().replace("+00:00", "Z"),
               "actual": None if np.isnan(v) else float(v), "expected": float(ex + med),
               "z": None if np.isnan(zz) else round(float(zz), 3)}
              for t, v, ex, zz in list(zip(s.index, s.to_numpy(), expected, z))[-3:]]
    top = []
    if z_last is not None and abs(z_last) >= limit:
        gap = float(actual) - exp_last
        top = [_attribution(dim, rows, start, end, secs, m, gap) for dim, rows in results[1:]]
    tail = min(len(s), 4 * m if m > 1 else 60)
    series = [{"t": t.isoformat().replace("+00:00", "Z"), "v": None if np.isnan(v) else float(v), "e": float(ex + med)}
              for t, v, ex in list(zip(s.index, s.to_numpy(), expected))[-tail:]]
    return {**base, "state": state, "actual": None if np.isnan(actual) else float(actual), "expected": exp_last,
            "lower": exp_last - THRESHOLD * scale, "upper": exp_last + THRESHOLD * scale, "change_pct": change,
            "z": None if z_last is None else round(z_last, 3), "direction": direction, "alert_z": limit,
            "zero_drop": bool(not np.isnan(actual) and float(actual) == 0 and exp_last > 0),
            "recent": recent, "top": top, "series": series}


def _check(p: WatchParams) -> dict[str, Any]:
    try:
        dc._public_host(p.host)
    except EngineError as err:
        code = "unreachable" if "Couldn't find" in str(err) else "private_host"
        return {"ok": False, "error": code, "message": dc._ERROR_TEXT[code]}
    start, end = _window(p)
    queries = _queries(p, start, end)
    try:
        results = _run_sql(p, queries)
    except Exception as err:  # noqa: BLE001 - driver errors become a code and a plain sentence
        msg = str(err).lower()
        if "does not exist" in msg and ("column" in msg or "relation" in msg) or "unknown column" in msg or "doesn't exist" in msg:
            return {"ok": False, "error": "schema", "message": "A table or column in this watch no longer exists."}
        code = dc.classify_db_error(str(err))
        return {"ok": False, "error": code, "message": dc._ERROR_TEXT[code]}
    return {"ok": True, **_judge(p, results, start, end)}


@capability("live.check", "connect", "Check a watched number",
            "Reads one number from a database over time (read-only, aggregated in the database), judges the last "
            "finished bucket against its normal band and says which values explain a move. Used by DSS Live.",
            WatchParams, needs_dataset=False, cacheable=False, tags=["live", "anomaly"])
def live_check(ctx, p: WatchParams):
    return _check(p)


@capability("live.preview", "connect", "Preview a watch",
            "Runs a watch once without saving it: the recent series, its normal band and how the last bucket looks.",
            WatchParams, needs_dataset=False, cacheable=False, tags=["live"])
def live_preview(ctx, p: WatchParams):
    r = _check(p)
    if r.get("ok"):
        r["preview"] = True
    return r


# ---- drill (the "why?" follow-ups) -----------------------------------------------------------------

class DrillParams(WatchParams):
    dimension: str = Field(..., description="Column to break the number down by.")
    window_buckets: int = Field(1, ge=1, le=48, description="How many of the latest finished buckets to look at.")
    compare: Literal["usual", "previous"] = Field(
        "usual", description="usual: the same slots in up to 4 earlier seasons (median). previous: the window just before.")

    @field_validator("dimension")
    @classmethod
    def _dim(cls, v):
        return _ident(v)


def _drill(p: DrillParams) -> dict[str, Any]:
    if p.spec.measure.agg not in ("count", "sum"):
        return {"ok": False, "error": "not_additive", "message": "Only counts and sums can be split into parts."}
    spec = p.spec.model_copy(update={"dimensions": [p.dimension]})
    q = p.model_copy(update={"spec": spec})
    try:
        dc._public_host(q.host)
    except EngineError as err:
        code = "unreachable" if "Couldn't find" in str(err) else "private_host"
        return {"ok": False, "error": code, "message": dc._ERROR_TEXT[code]}
    start, end = _window(q)
    try:
        results = _run_sql(q, _queries(q, start, end))
    except Exception as err:  # noqa: BLE001
        msg = str(err).lower()
        if "does not exist" in msg and ("column" in msg or "relation" in msg) or "unknown column" in msg or "doesn't exist" in msg:
            return {"ok": False, "error": "schema", "message": "That column isn't in the table."}
        code = dc.classify_db_error(str(err))
        return {"ok": False, "error": code, "message": dc._ERROR_TEXT[code]}
    secs = BUCKETS[spec.bucket]
    m = SEASON[spec.bucket]
    rows = dict(results).get(p.dimension) or []
    idx = pd.date_range(start, end - timedelta(seconds=secs), freq=f"{secs}s", tz="UTC")
    if not rows:
        return {"ok": True, "state": "no_data", "dimension": p.dimension, "values": [], "rows_read": 0}
    df = pd.DataFrame(rows, columns=["b", "d", "v"])
    df["b"] = df["b"].map(_ts)
    df["d"] = df["d"].map(lambda x: "(empty)" if x is None else str(x))
    df["v"] = df["v"].astype(float)
    top = df.groupby("d")["v"].sum().abs().nlargest(MAX_DIM_VALUES).index
    df.loc[~df["d"].isin(top), "d"] = "(other)"
    wide = df.pivot_table(index="b", columns="d", values="v", aggfunc="sum").reindex(idx).fillna(0.0)
    w = p.window_buckets
    win = wide.iloc[-w:]
    if p.compare == "previous":
        base = wide.iloc[-2 * w:-w].sum() if len(wide) >= 2 * w else wide.iloc[:-w].sum()
    else:
        parts = []
        for k in range(1, 5):
            lo, hi = len(wide) - w - k * m, len(wide) - k * m
            if lo < 0:
                break
            parts.append(wide.iloc[lo:hi].sum())
        base = pd.concat(parts, axis=1).median(axis=1) if parts else wide.iloc[:-w].mean() * w
    actual = win.sum()
    gap = float(actual.sum() - base.sum())
    delta = (actual - base)
    order = delta.abs().sort_values(ascending=False).index[:10]
    values = [{"value": str(n), "actual": float(actual[n]), "expected": round(float(base[n]), 4),
               "change_pct": (round(float((actual[n] - base[n]) / base[n] * 100), 2) if base[n] else None),
               "share": (round(float(delta[n]) / gap, 4) if gap else 0.0)} for n in order]
    return {"ok": True, "state": "ok", "dimension": p.dimension, "compare": p.compare, "window_buckets": w,
            "window_start": win.index[0].isoformat(), "window_end": end.isoformat(),
            "actual": float(actual.sum()), "expected": round(float(base.sum()), 4), "gap": round(gap, 4),
            "values": values, "rows_read": int(sum(len(r) for _, r in results))}


@capability("live.drill", "connect", "Break a watched number down",
            "Splits a watched count or sum by one column over the latest buckets and compares each value with its "
            "usual level or the window before, so a follow-up question gets a real answer. Used by DSS Live.",
            DrillParams, needs_dataset=False, cacheable=False, tags=["live"])
def live_drill(ctx, p: DrillParams):
    return _drill(p)


# ---- predictions (Phase 6) -------------------------------------------------------------------------
#
# Three small predictions, each said only when the numbers back it:
#   live.runout   when stock or capacity runs out at the current pace (a daily demand forecast)
#   live.gaps     customers (any entity) who have gone quiet for longer than their own normal gap
#   live.pattern  whether a new incident has the same shape as an earlier one in the same watch

def _db_error(err: Exception, schema_text: str) -> dict[str, Any]:
    msg = str(err).lower()
    if "does not exist" in msg and ("column" in msg or "relation" in msg) or "unknown column" in msg or "doesn't exist" in msg:
        return {"ok": False, "error": "schema", "message": schema_text}
    code = dc.classify_db_error(str(err))
    return {"ok": False, "error": code, "message": dc._ERROR_TEXT[code]}


def _host_error(host: str) -> dict[str, Any] | None:
    try:
        dc._public_host(host)
    except EngineError as err:
        code = "unreachable" if "Couldn't find" in str(err) else "private_host"
        return {"ok": False, "error": code, "message": dc._ERROR_TEXT[code]}
    return None


def _day(t: pd.Timestamp | datetime) -> str:
    return pd.Timestamp(t).strftime("%Y-%m-%d")


class StockSource(BaseModel):
    table: str = Field(..., max_length=130)
    column: str
    filters: list[Filter] = Field(default_factory=list, max_length=10)

    @field_validator("table")
    @classmethod
    def _table(cls, v):
        return Source(table=v).table

    @field_validator("column")
    @classmethod
    def _col(cls, v):
        return _ident(v)


class RunoutParams(WatchParams):
    stock: StockSource | None = Field(None, description="Where the stock left is: SUM(column) over this table and filters, read now.")
    stock_value: float | None = Field(None, ge=0, description="A fixed stock or capacity, when it isn't in the database.")
    horizon_days: int = Field(7, ge=1, le=30, description="How far ahead the user cares about.")


RUNOUT_MODELS = ("seasonal_naive", "ets", "theta")


def _ensemble(y: np.ndarray, h: int, m: int) -> np.ndarray:
    """Mean of the ts.forecast forecasters that fit; demand can't go below zero."""
    from .timeseries import MODELS

    preds = []
    for name in RUNOUT_MODELS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pr = np.asarray(MODELS[name](y, h, m if len(y) >= 2 * m + 2 else 1, 0.9)[0], float)
            if pr.shape == (h,) and np.isfinite(pr).all():
                preds.append(pr)
        except Exception:  # noqa: BLE001 - a model that can't fit is left out
            continue
    if not preds:
        raise EngineError("No forecaster could fit the demand.")
    return np.clip(np.mean(preds, axis=0), 0, None)


def _runout_days(stock: float, cum: np.ndarray) -> int | None:
    """1-based day when the cumulative demand first reaches the stock."""
    hit = np.nonzero(cum >= stock)[0]
    return int(hit[0]) + 1 if len(hit) else None


def _runout(p: RunoutParams) -> dict[str, Any]:
    if p.spec.measure.agg not in ("count", "sum"):
        return {"ok": False, "error": "not_additive", "message": "Run-out needs a count or a sum to measure demand."}
    if (p.stock is None) == (p.stock_value is None):
        return {"ok": False, "error": "invalid", "message": "Give the stock as a table column or as a number, not both."}
    bad = _host_error(p.host)
    if bad:
        return bad
    h = min(2 * p.horizon_days, 60)                  # look past the horizon so a late day can still be named
    lookback = min(400, max(p.spec.lookback_days, 56, 2 * h + 21))
    spec = p.spec.model_copy(update={"bucket": "1d", "dimensions": [], "lookback_days": lookback})
    q = p.model_copy(update={"spec": spec})
    start, end = _window(q)
    queries = _queries(q, start, end)
    if p.stock is not None:
        params: dict[str, Any] = {}
        where = " AND ".join(_filter_sql(p.engine, p.stock.filters, params, "s")) or "1=1"
        queries.append(("stock", f"SELECT SUM({_q(p.engine, p.stock.column)}) AS v FROM {_q(p.engine, p.stock.table)} WHERE {where}", params))
    try:
        results = _run_sql(q, queries)
    except Exception as err:  # noqa: BLE001
        return _db_error(err, "A table or column for this run-out no longer exists.")
    rows = results[0][1]
    stock_rows = dict(results).get("stock")
    stock = p.stock_value if p.stock is None else float((stock_rows or [(None,)])[0][0] or 0.0)
    base = {"ok": True, "stock": stock, "horizon_days": p.horizon_days, "today": _day(end), "bucket_end": end.isoformat().replace("+00:00", "Z"),
            "rows_read": int(sum(len(r) for _, r in results)), "measure": spec.measure.agg}
    if not rows:
        return {**base, "state": "no_data", "history_days": 0}
    s = _series(rows, start, end, 86400, True)
    s = s[s.index >= _ts(rows[0][0]).floor("1D")]
    y = s.to_numpy(float)
    base["history_days"] = len(y)
    base["recent"] = [{"date": _day(t), "value": float(v)} for t, v in zip(s.index[-28:], y[-28:])]
    if stock <= 0:
        return {**base, "state": "out"}
    windows = min(14, len(y) - h - 14)
    if windows < 3:
        return {**base, "state": "learning", "needs_days": h + 17}
    point = _ensemble(y, h, 7)
    errs = []
    for w in range(windows):          # rolling origins one day apart: how wrong the running total was, k days ahead
        cut = len(y) - h - w
        errs.append(np.cumsum(y[cut: cut + h]) - np.cumsum(_ensemble(y[:cut], h, 7)))
    E = np.array(errs)
    if windows >= 8:
        lo_q, hi_q = np.quantile(E, 0.05, axis=0), np.quantile(E, 0.95, axis=0)
    else:
        sd = E.std(axis=0, ddof=1)
        lo_q, hi_q = E.mean(axis=0) - 1.645 * sd, E.mean(axis=0) + 1.645 * sd
    cum = np.cumsum(point)
    cum_lo = np.maximum.accumulate(np.clip(cum + lo_q, 0, None))
    cum_hi = np.maximum(np.maximum.accumulate(cum + hi_q), cum)
    if cum[-1] <= 1e-9:
        return {**base, "state": "no_demand"}
    likely, earliest, latest = _runout_days(stock, cum), _runout_days(stock, cum_hi), _runout_days(stock, cum_lo)
    day = lambda k: None if k is None else _day(end + timedelta(days=k - 1))   # day 1 is today
    days = [{"date": day(k + 1), "demand": round(float(point[k]), 4), "total": round(float(cum[k]), 4),
             "total_low": round(float(cum_lo[k]), 4), "total_high": round(float(cum_hi[k]), 4)} for k in range(h)]
    return {**base, "state": "runs_out" if likely is not None and likely <= p.horizon_days else "safe",
            "days_left": None if likely is None else likely - 1, "likely_day": day(likely), "earliest_day": day(earliest),
            "latest_day": day(latest), "spread_days": None if latest is None or earliest is None else latest - earliest,
            "daily_demand": round(float(np.mean(point[: p.horizon_days])), 4), "forecast": days,
            "models": list(RUNOUT_MODELS), "backtest_windows": windows, "level": 0.9}


@capability("live.runout", "connect", "Forecast when stock runs out",
            "Forecasts daily demand from a watched count or sum (the ts.forecast seasonal naive, ETS and Theta models, averaged), "
            "reads the stock left (a column total or a fixed number) and finds the day the running total passes it, with a 90% "
            "range from rolling backtests. Used by DSS Live.",
            RunoutParams, needs_dataset=False, cacheable=False, tags=["live", "forecasting"])
def live_runout(ctx, p: RunoutParams):
    return _runout(p)


class GapsParams(WatchParams):
    entity_column: str = Field(..., description="Who goes quiet: a customer, account or store column.")
    value_column: str | None = Field(None, description="What each one is worth (summed). Without it, the number of active days.")
    min_events: int = Field(6, ge=3, le=100, description="Active days needed before a usual gap is trusted.")
    history_days: int = Field(180, ge=14, le=400)
    top: int = Field(10, ge=1, le=50)

    @field_validator("entity_column")
    @classmethod
    def _e(cls, v):
        return _ident(v)

    @field_validator("value_column")
    @classmethod
    def _v(cls, v):
        return None if v is None else _ident(v)


MAX_GAP_ROWS = 500_000


def _gaps(p: GapsParams) -> dict[str, Any]:
    bad = _host_error(p.host)
    if bad:
        return bad
    now = (pd.Timestamp(p.now).to_pydatetime() if p.now else datetime.now(timezone.utc))
    now = (now if now.tzinfo else now.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    today = datetime.fromtimestamp(int(now.timestamp()) // 86400 * 86400, timezone.utc)
    start = today - timedelta(days=p.history_days)
    e = p.engine
    params: dict[str, Any] = {"w_start": start.replace(tzinfo=None), "w_end": now.replace(tzinfo=None)}
    where = _where(e, p.spec, params)
    ent = _q(e, p.entity_column)
    day = _bucket_sql(e, _q(e, p.spec.time_column), 86400)
    val = f"SUM({_q(e, p.value_column)})" if p.value_column else "COUNT(*)"
    sql = (f"SELECT {ent} AS e, {day} AS d, {val} AS v FROM {_q(e, p.spec.source.table)} "
           f"WHERE {where} AND {ent} IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 2 LIMIT {MAX_GAP_ROWS + 1}")
    try:
        rows = _run_sql(p, [("gaps", sql, params)])[0][1]
    except Exception as err:  # noqa: BLE001
        return _db_error(err, "A table or column for quiet customers no longer exists.")
    base = {"ok": True, "as_of": _day(today), "history_days": p.history_days, "rows_read": len(rows), "min_events": p.min_events}
    if len(rows) > MAX_GAP_ROWS:
        return {"ok": False, "error": "too_big", "message": "There are too many customers and days to check. Narrow it with a filter."}
    if not rows:
        return {**base, "state": "no_data", "entities_checked": 0, "quiet_count": 0, "quiet": []}
    df = pd.DataFrame(rows, columns=["e", "d", "v"])
    df["e"] = df["e"].map(str)
    df["d"] = df["d"].map(lambda x: _ts(x).floor("1D"))
    df["v"] = df["v"].astype(float).fillna(0.0)
    tday = pd.Timestamp(today)
    quiet, checked = [], 0
    for name, g in df.groupby("e", sort=False):
        days = g["d"].drop_duplicates().sort_values()
        if len(days) < p.min_events:
            continue
        checked += 1
        gaps = np.diff(days.to_numpy()).astype("timedelta64[D]").astype(float)
        usual, p95 = float(np.median(gaps)), float(np.percentile(gaps, 95))
        current = float((tday - days.iloc[-1]).days)
        if current > 2 * usual and current > p95:
            quiet.append({"entity": name, "last_seen": _day(days.iloc[-1]), "current_gap_days": current,
                          "usual_gap_days": usual, "p95_gap_days": round(p95, 2), "events": int(len(days)),
                          "value": round(float(g["v"].sum()), 4)})
    quiet.sort(key=lambda r: (-r["value"], r["entity"]))
    return {**base, "state": "ok", "entities_checked": checked, "quiet_count": len(quiet), "quiet": quiet[: p.top],
            "value": "sum" if p.value_column else "active_days"}


@capability("live.gaps", "connect", "Find customers who have gone quiet",
            "For every customer (or any entity) with enough history, compares the days since its last activity with its own "
            "usual gap (median) and its 95th percentile gap, and lists the quiet ones by what they are worth. Used by DSS Live.",
            GapsParams, needs_dataset=False, cacheable=False, tags=["live", "customers"])
def live_gaps(ctx, p: GapsParams):
    return _gaps(p)


class Segment(BaseModel):
    dimension: str = Field(..., max_length=64)
    value: str = Field(..., max_length=200)
    share: float = Field(..., ge=-10, le=10)


class Shape(BaseModel):
    direction: Literal["up", "down"]
    change_pct: float | None = None
    z: float | None = None
    buckets_to_peak: int = Field(1, ge=1, le=10_000)
    segments: list[Segment] = Field(default_factory=list, max_length=9)


class PastShape(Shape):
    id: str = Field(..., max_length=64)
    opened_at: str = Field(..., max_length=40)


class PatternParams(BaseModel):
    current: Shape
    past: list[PastShape] = Field(default_factory=list, max_length=200)
    threshold: float = Field(0.85, ge=0.5, le=1.0)


def _vector(s: Shape, keys: list[str]) -> np.ndarray:
    sign = 1.0 if s.direction == "up" else -1.0
    depth = 0.0 if s.change_pct is None else float(np.clip(s.change_pct / 100, -2, 2))
    size = 0.0 if s.z is None else float(np.clip(abs(s.z) / 10, 0, 2)) * sign
    seg = {f"{x.dimension}={x.value}": x.share for x in s.segments}
    return np.array([sign, depth, size, sign / s.buckets_to_peak, *[seg.get(k, 0.0) * sign for k in keys]], float)


def _pattern(p: PatternParams) -> dict[str, Any]:
    keys = sorted({f"{x.dimension}={x.value}" for s in [p.current, *p.past] for x in s.segments})
    cur = _vector(p.current, keys)
    scores = []
    for past in p.past:
        v = _vector(past, keys)
        denom = float(np.linalg.norm(cur) * np.linalg.norm(v))
        sim = float(cur @ v / denom) if denom else 0.0
        scores.append({"id": past.id, "opened_at": past.opened_at, "similarity": round(sim, 4), "same_direction": past.direction == p.current.direction})
    scores.sort(key=lambda r: -r["similarity"])
    best = next((r for r in scores if r["same_direction"] and r["similarity"] >= p.threshold), None)
    return {"ok": True, "compared": len(scores), "threshold": p.threshold, "match": best, "closest": scores[:3]}


@capability("live.pattern", "connect", "Compare an incident with earlier ones",
            "Compares a new incident's shape (direction, depth, size, speed and which segments moved) with earlier incidents "
            "of the same watch by cosine similarity, and names the closest one when it is at least the threshold. Used by DSS Live.",
            PatternParams, needs_dataset=False, cacheable=False, tags=["live"])
def live_pattern(ctx, p: PatternParams):
    return _pattern(p)
