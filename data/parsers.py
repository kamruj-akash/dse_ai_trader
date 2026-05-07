"""Parse StockNow JSON payloads into clean pandas DataFrames.

The shape of each endpoint was discovered empirically — see comments
inside each function for the actual payload layout.
"""
from __future__ import annotations
from datetime import datetime
import pandas as pd
import numpy as np
from utils.helpers import safe_float, safe_int, parse_date, annualise_eps


# ----------------------------------------------------------------- INSTRUMENTS

def parse_instruments(payload: dict, sectors: dict) -> pd.DataFrame:
    """Convert /instruments dict to DataFrame with one row per ticker.

    Source fields: sector_id, code, name, category, open, high, low, close,
    7d/15d/30d/90d/180d/365d (period closes), ycp, trades, volume, value
    (turnover in Cr), yearly_high, yearly_low, floor, nv (face value),
    new_value, sme, analysisTitle, updated_at.
    """
    rows = []
    for code, v in payload.items():
        if not isinstance(v, dict):
            continue
        # Skip sector-aggregate pseudo-rows that StockNow returns inside the
        # instruments payload (codes like "Mutual Funds", "Bank", "IT Sector").
        # Real tickers are uppercase symbols without whitespace.
        if not code or " " in code or "&" in code or any(c.islower() for c in code):
            continue
        sid = v.get("sector_id")
        if sid is None and code not in ("DSEX", "DS30", "DSES", "DSE30"):
            continue
        sector = (sectors.get(str(sid)) or sectors.get(sid) or {}).get("name") if sid else None
        rows.append({
            "ticker": code,
            "name": v.get("name"),
            "sector_id": sid,
            "sector": sector,
            "category": v.get("category") or "",
            "open": safe_float(v.get("open")),
            "high": safe_float(v.get("high")),
            "low": safe_float(v.get("low")),
            "close": safe_float(v.get("close")),
            "ycp": safe_float(v.get("ycp")),                 # yesterday's close
            "trades": safe_int(v.get("trades")),
            "volume": safe_int(v.get("volume")),
            "turnover_cr": safe_float(v.get("value")),       # turnover in crore BDT
            "yearly_high": safe_float(v.get("yearly_high")),
            "yearly_low": safe_float(v.get("yearly_low")),
            "floor_price": safe_float(v.get("floor")),
            # DSE convention: face value is 10 BDT for all listed equities
            # (the StockNow "nv" field is actually share-count in lakhs, not face value).
            "face_value": 10.0,
            "nv_raw": safe_float(v.get("nv")),
            "ret_7d": _pct_change(v.get("close"), v.get("7d")),
            "ret_15d": _pct_change(v.get("close"), v.get("15d")),
            "ret_30d": _pct_change(v.get("close"), v.get("30d")),
            "ret_90d": _pct_change(v.get("close"), v.get("90d")),
            "ret_180d": _pct_change(v.get("close"), v.get("180d")),
            "ret_365d": _pct_change(v.get("close"), v.get("365d")),
            "is_sme": bool(v.get("sme")),
            "analysis_title": v.get("analysisTitle") or "",
            "updated_at": v.get("updated_at"),
            "spot": safe_float(v.get("spot")),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["change"] = df["close"] - df["ycp"]
    df["change_pct"] = (df["change"] / df["ycp"].replace(0, np.nan)) * 100
    df["high_low_pct"] = ((df["yearly_high"] - df["yearly_low"]) /
                          df["yearly_low"].replace(0, np.nan)) * 100
    df["pos_in_yearly_range"] = ((df["close"] - df["yearly_low"]) /
                                  (df["yearly_high"] - df["yearly_low"]).replace(0, np.nan))
    return df


def _pct_change(now, past):
    n, p = safe_float(now), safe_float(past)
    if not p or p == 0 or np.isnan(p) or np.isnan(n):
        return float("nan")
    return (n - p) / p * 100


# --------------------------------------------------------------------- HISTORY

def parse_daily_history(raw: list) -> pd.DataFrame:
    """Convert StockNow daily history payload to OHLCV DataFrame.

    Payload layout (verified): a list of 6 sub-arrays each of length N:
        [opens], [highs], [lows], [closes], [volumes], [unix_timestamps]
    Times are in seconds. Returns DataFrame indexed by datetime.
    """
    if not raw or not isinstance(raw, list) or len(raw) < 6:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    opens, highs, lows, closes, volumes, ts = raw[0], raw[1], raw[2], raw[3], raw[4], raw[5]
    n = min(len(opens), len(highs), len(lows), len(closes), len(volumes), len(ts))
    if n == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame({
        "open": opens[:n],
        "high": highs[:n],
        "low": lows[:n],
        "close": closes[:n],
        "volume": volumes[:n],
        "ts": ts[:n],
    })
    df["date"] = pd.to_datetime(df["ts"], unit="s")
    df = df.drop(columns=["ts"]).set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["close"])
    return df


# ---------------------------------------------------------------- FUNDAMENTALS

# Mapping from StockNow meta_key → our normalised column name
FUND_FIELD_MAP = {
    "earning_per_share": "eps_annual",
    "net_asset_val_per_share": "nav",
    "nocf_per_share": "nocf_per_share",
    "q1_eps_cont_op": "q1_eps",
    "q2_eps_cont_op": "q2_eps",
    "q3_eps_cont_op": "q3_eps",
    "q3_nine_months_eps": "nine_month_eps",
    "half_year_eps_cont_op": "half_year_eps",
    "cash_dividend": "cash_dividend",
    "stock_dividend": "stock_dividend",
    "paid_up_capital": "paid_up_capital_cr",
    "authorized_capital": "authorized_capital_cr",
    "reserve_and_surp": "reserve_cr",
    "total_no_securities": "total_shares",
    "long_term_loan": "long_term_loan_cr",
    "short_term_loan": "short_term_loan_cr",
    "share_percentage_director": "ownership_director",
    "share_percentage_foreign": "ownership_foreign",
    "share_percentage_govt": "ownership_govt",
    "share_percentage_institute": "ownership_institute",
    "share_percentage_public": "ownership_public",
    "listing_year": "listing_year",
    "year_end": "year_end",
    "last_agm_held": "last_agm_held",
    "ds30_listed": "in_ds30",
    "dsex_listed": "in_dsex",
    "operational_status": "operational_status",
    "circuit_up": "circuit_up",
    "circuit_down": "circuit_down",
    "record_date": "record_date",
}


def parse_fundamentals(payload: dict) -> pd.DataFrame:
    """Flatten the nested /fundamentals payload into one row per ticker."""
    rows = []
    for code, fields in payload.items():
        if not isinstance(fields, dict):
            continue
        row: dict = {"ticker": code}
        for src_key, dst_key in FUND_FIELD_MAP.items():
            entry = fields.get(src_key)
            if isinstance(entry, list) and entry:
                row[dst_key] = entry[-1].get("meta_value")
                row[f"{dst_key}_date"] = entry[-1].get("meta_date")
        # Coerce numeric columns
        for k in [
            "eps_annual", "nav", "nocf_per_share", "q1_eps", "q2_eps", "q3_eps",
            "nine_month_eps", "half_year_eps", "cash_dividend", "stock_dividend",
            "paid_up_capital_cr", "authorized_capital_cr", "reserve_cr",
            "total_shares", "long_term_loan_cr", "short_term_loan_cr",
            "ownership_director", "ownership_foreign", "ownership_govt",
            "ownership_institute", "ownership_public", "circuit_up", "circuit_down",
        ]:
            if k in row:
                row[k] = safe_float(row[k])
        for k in ["listing_year", "in_ds30", "in_dsex"]:
            if k in row:
                row[k] = safe_int(row[k])
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Derive trailing-twelve-month EPS using available quarter data
    def _ttm_eps(r):
        return annualise_eps([r.get("q1_eps"), r.get("q2_eps"), r.get("q3_eps")])

    df["eps_ttm"] = df.apply(_ttm_eps, axis=1)
    # Use TTM if better than last annual
    df["eps_used"] = df["eps_ttm"].where(df["eps_ttm"].notna(), df.get("eps_annual"))

    # Quarterly trend: compare q3 vs q1
    df["eps_q_trend_pct"] = (
        (df["q3_eps"] - df["q1_eps"]) / df["q1_eps"].abs().replace(0, np.nan) * 100
    )
    return df


# ------------------------------------------------------------------ NEWS / EVENTS

def parse_events(payload: list) -> pd.DataFrame:
    if not payload:
        return pd.DataFrame()
    rows = []
    for ev in payload:
        rows.append({
            "ticker": ev.get("code"),
            "type": ev.get("type"),
            "date": ev.get("date"),
            "time": ev.get("time"),
            "post_date": ev.get("postDate"),
            "open_at_post": safe_float(ev.get("open")),
        })
    return pd.DataFrame(rows)


def parse_block_trades(payload: list) -> pd.DataFrame:
    if not payload:
        return pd.DataFrame()
    rows = []
    for b in payload:
        rows.append({
            "ticker": b.get("code"),
            "min_price": safe_float(b.get("minPrice")),
            "max_price": safe_float(b.get("maxPrice")),
            "trades": safe_int(b.get("trades")),
            "volume": safe_int(b.get("volume")),
            "value_cr": safe_float(b.get("value")),
            "date": b.get("date"),
        })
    return pd.DataFrame(rows)


def parse_news(payload: dict) -> pd.DataFrame:
    if not payload or "data" not in payload:
        return pd.DataFrame()
    rows = []
    for n in payload["data"]:
        rows.append({
            "id": n.get("id"),
            "prefix": n.get("prefix"),
            "title": n.get("title"),
            "details": n.get("details"),
            "post_date": n.get("post_date"),
        })
    return pd.DataFrame(rows)
