"""Leitura dos CSVs de estratégia exportados pelos dashboards.

Fica num módulo sem Streamlit para que o gerador de dicas diário (scripts/generate_daily_entries.py)
possa usar o mesmo parser do dashboard sem importar o app, que exige login ao ser importado.
"""
import io
import json
import re
from typing import Any, List

import pandas as pd


def _is_likely_marketfeeder_statement_csv(file_bytes: bytes) -> bool:
    """Retorna True se a primeira celula da primeira linha for 'Back' ou 'Market P/L' (CSV sem header do MarketFeeder)."""
    import csv
    buf = io.BytesIO(file_bytes)
    try:
        reader = csv.reader(io.TextIOWrapper(buf, encoding="utf-8", errors="replace"), quoting=csv.QUOTE_MINIMAL)
        first_row = next(reader, None)
    except Exception:
        return False
    if not first_row:
        return False
    first_cell = str(first_row[0]).strip() if first_row else ""
    return first_cell in ("Back", "Market P/L")


def parse_strategies_csv(uploaded_file: Any) -> List[dict]:
    """Lê CSV e devolve lista de dicts; colunas que parecem JSON são parseadas. Guard rail: se for statement MarketFeeder, retorna [] (use import_feedback no caller)."""
    if uploaded_file is None:
        return []
    raw = uploaded_file.read() if hasattr(uploaded_file, "read") else b""
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    if _is_likely_marketfeeder_statement_csv(raw):
        return []
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding="utf-8")
    except Exception:
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
        except Exception:
            return []
    if df.empty:
        return []
    # Validar colunas tipicas de estrategia (evitar aplicar CSV que nao e estrategia)
    first_row = df.columns.tolist() if len(df.columns) > 0 else []
    strategy_like = any(
        c for c in first_row
        if str(c).strip() in ("rule_select_label", "source_select_label", "market", "entry_type", "strategy_name")
    )
    if not strategy_like and len(first_row) >= 1:
        first_cell = str(first_row[0]).strip() if first_row else ""
        if first_cell in ("Back", "Market P/L"):
            return []
    out = []
    for _, row in df.iterrows():
        d = {}
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                continue
            if isinstance(val, str) and val.strip().startswith(("[", "{")):
                try:
                    val = json.loads(val)
                except (json.JSONDecodeError, TypeError):
                    pass
            d[col] = val
        if "only_value_bets" in d and isinstance(d["only_value_bets"], str):
            d["only_value_bets"] = d["only_value_bets"].strip().lower() in ("true", "1", "yes")
        if isinstance(d.get("strategy_name"), str):
            s = d["strategy_name"].strip()
            s2 = re.split(r"\s*\u2022?\s*PNL:\s*", s, maxsplit=1)[0]
            d["strategy_name"] = s2.rstrip(" \u2022").strip()
        out.append(d)
    return out
