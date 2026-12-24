"""Leitura do extrato da MarketFeeder (CSV sem cabeçalho)."""

import io
import datetime
from typing import Tuple
import re

import pandas as pd

from src.horses.utils.text import normalize_track_name


# MarketFeeder statement CSV (sem header): type, env, placed_dt, sport, event_path, selection, stake, price, profit, balance, trigger
_MF_STATEMENT_COLS = [
    "type", "env", "placed_dt", "sport", "event_path", "selection", "stake", "price", "profit", "balance", "trigger"
]


def _parse_event_path_mf(event_path: str) -> dict:
    """Extrai provider, track_raw, off_time, grade_distance de event_path (formato Greyhound Racing / ...)."""
    out = {"provider": "", "track_raw": "", "off_time": "", "grade_distance": ""}
    s = str(event_path or "").strip()
    if not s:
        return out
    m_prov = re.search(r"Greyhound Racing\s*/\s*([^/]+?)(?:\s*/\s*|$)", s)
    if m_prov:
        out["provider"] = m_prov.group(1).strip()
    m_time = re.search(r"/\s*(\d{1,2}:\d{2})\s+([A-Za-z\s]+?)\s+\d{1,2}(?:st|nd|rd|th)\s+\w+\s+-", s)
    if m_time:
        out["off_time"] = m_time.group(1).strip()
        out["track_raw"] = m_time.group(2).strip()
    if not out["track_raw"]:
        m_track = re.search(r"\d{1,2}:\d{2}\s+([A-Za-z\s]+?)\s+\d{1,2}(?:st|nd|rd|th)", s)
        if m_track:
            out["track_raw"] = m_track.group(1).strip()
        m_off = re.search(r"(\d{1,2}:\d{2})\s+[A-Za-z]", s)
        if m_off:
            out["off_time"] = m_off.group(1).strip()
    m_grade = re.search(r"\s-\s+([A-Z]\d+\s+\d+m)\s*-", s)
    if m_grade:
        out["grade_distance"] = m_grade.group(1).strip()
    if not out["grade_distance"]:
        m_grade = re.search(r"([A-Z]\d+\s+\d+m)", s, re.IGNORECASE)
        if m_grade:
            out["grade_distance"] = m_grade.group(1).strip()
    return out


def parse_marketfeeder_statement(file_bytes: bytes) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Le CSV do MarketFeeder (sem header). Retorna (df_bets, df_market_pl, total_commission)."""
    import csv
    buf = io.BytesIO(file_bytes)
    reader = csv.reader(io.TextIOWrapper(buf, encoding="utf-8", errors="replace"), quoting=csv.QUOTE_MINIMAL)
    rows = list(reader)
    if not rows:
        return (pd.DataFrame(columns=_MF_STATEMENT_COLS), pd.DataFrame(columns=_MF_STATEMENT_COLS), 0.0)
    n_cols = len(_MF_STATEMENT_COLS)
    data = []
    for row in rows:
        if len(row) < n_cols:
            row = row + [""] * (n_cols - len(row))
        else:
            row = row[:n_cols]
        data.append(row)
    df = pd.DataFrame(data, columns=_MF_STATEMENT_COLS)
    df["placed_dt"] = pd.to_datetime(df["placed_dt"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    for col in ("stake", "price", "profit", "balance"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df_bets = df[df["type"].astype(str).str.strip().isin(("Back", "Lay"))].copy()
    df_market_pl = df[df["type"].astype(str).str.strip() == "Market P/L"].copy()
    df_commission = df[df["type"].astype(str).str.strip() == "Commission"]
    total_commission = float(pd.to_numeric(df_commission["profit"], errors="coerce").fillna(0).sum())
    if df_bets.empty:
        return (df_bets, df_market_pl, total_commission)
    df_bets["entry_type"] = df_bets["type"].astype(str).str.strip().str.lower()
    trap_series = df_bets["selection"].astype(str).str.extract(r"^\s*(\d+)\.\s*", expand=False)
    df_bets["selection_trap"] = pd.to_numeric(trap_series, errors="coerce").astype("Int64")
    df_bets["selection_name"] = df_bets["selection"].astype(str).str.replace(r"^\s*\d+\.\s*", "", regex=True).str.strip()
    parsed = df_bets["event_path"].astype(str).map(_parse_event_path_mf)
    df_bets["provider"] = parsed.map(lambda x: x["provider"])
    df_bets["track_raw"] = parsed.map(lambda x: x["track_raw"])
    df_bets["off_time"] = parsed.map(lambda x: x["off_time"])
    df_bets["grade_distance"] = parsed.map(lambda x: x["grade_distance"])
    df_bets["track_clean"] = df_bets["track_raw"].astype(str).map(normalize_track_name)

    def _combine_race_time(row: pd.Series) -> str:
        dt = row.get("placed_dt")
        off = str(row.get("off_time") or "").strip()
        if pd.isna(dt) or not off:
            return ""
        try:
            d = dt.date() if hasattr(dt, "date") else dt
            parts = off.split(":")
            h = int(parts[0]) if len(parts) > 0 else 0
            m = int(parts[1]) if len(parts) > 1 else 0
            t = datetime.time(h, m, 0)
            combined = datetime.datetime.combine(d, t)
            return combined.strftime("%Y-%m-%dT%H:%M")
        except (ValueError, TypeError, AttributeError):
            return ""

    df_bets["race_time_iso"] = df_bets.apply(_combine_race_time, axis=1)
    race_date_series = pd.to_datetime(df_bets["race_time_iso"], format="%Y-%m-%dT%H:%M", errors="coerce").dt.strftime("%Y-%m-%d")
    df_bets["race_date"] = race_date_series.fillna("")
    sel_name_clean = df_bets["selection_name"].fillna("").astype(str).str.strip()
    df_bets["join_key_stmt"] = (
        df_bets["race_date"].astype(str) + "|" +
        df_bets["track_clean"].fillna("").astype(str) + "|" +
        df_bets["off_time"].fillna("").astype(str) + "|" +
        sel_name_clean + "|" +
        df_bets["entry_type"].astype(str)
    )
    return (df_bets, df_market_pl, total_commission)
