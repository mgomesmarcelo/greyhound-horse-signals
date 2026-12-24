"""Estratégias salvas: estado da tela, exportação e importação em CSV, nomes e consolidação."""

import datetime
import hashlib
import io
import json
from typing import Any, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src.greyhounds.config import RULE_LABELS_INV, SOURCE_LABELS_INV
from src.greyhounds.utils.strategy_name import format_strategy_name
from src.greyhounds.dashboard.data import _get_signals_mtime, load_signals_enriched
from src.greyhounds.dashboard.filters import _build_mask_from_strategy, _rule_label_to_slug


def get_group_key(strategy_dict: dict) -> Tuple[str, str, str, str]:
    """
    Extrai (region, source_slug, market, rule_slug) de um strategy_dict.
    Usa source_select_label, market, rule_select_label, region_select.
    """
    region_val = strategy_dict.get("region_select", st.session_state.get("region_select", "UK"))
    source_val = strategy_dict.get("source_select_label", "top3")
    market_val = strategy_dict.get("market", "win")
    rule_val = strategy_dict.get("rule_select_label", "terceiro_queda50")
    source_slug = SOURCE_LABELS_INV.get(source_val, source_val) if isinstance(source_val, str) else "top3"
    rule_slug = RULE_LABELS_INV.get(rule_val, rule_val) if isinstance(rule_val, str) else "terceiro_queda50"
    if rule_slug == rule_val and "Forecast Odds" in str(rule_val):
        rule_slug = "forecast_odds"
    return (region_val, source_slug, market_val, rule_slug)


def _shorten_filename(name: Optional[str], max_len: int = 55) -> str:
    """Encurta nome de arquivo preservando extensao; retorna prefix...suffix.ext se exceder max_len."""
    if not name or not (name := name.strip()):
        return ""
    if len(name) <= max_len:
        return name
    # Preservar extensao (ex.: .csv)
    if "." in name:
        base, ext = name.rsplit(".", 1)
        ext = "." + ext
    else:
        base, ext = name, ""
    available = max_len - len(ext) - 3  # 3 = "..."
    if available <= 0:
        return name[:max_len]
    if len(base) <= available:
        return name
    prefix_len = available // 2
    suffix_len = available - prefix_len
    return f"{base[:prefix_len]}...{base[-suffix_len:]}{ext}"


def _format_strategy_line(strategy_dict: dict, tail: str = "") -> str:
    """Formata uma linha em markdown: [import_filename] -> strategy_name (uma linha limpa; tail nao usado na UI)."""
    fname = (strategy_dict.get("import_filename") or "").strip()
    sname = (strategy_dict.get("strategy_name") or "Sem nome").strip()
    if fname:
        fname = _shorten_filename(fname)
    prefix = f"[{fname}] -> " if fname else ""
    
    greens = strategy_dict.get("_greens")
    reds = strategy_dict.get("_reds")
    stats = ""
    if greens is not None and reds is not None:
        stats = f" *(Greens: {greens} | Reds: {reds})*"

    return f"{prefix}**{sname}**{stats}"


def _visualize_label(strategy_dict: dict) -> str:
    """Monta o label da opcao 'Visualizar': Estrategia: [arquivo] -> strategy_name (ou so strategy_name se sem arquivo)."""
    name = (strategy_dict.get("strategy_name") or "Sem nome").strip()
    fname = (strategy_dict.get("import_filename") or "").strip()
    if fname:
        fname = _shorten_filename(fname)
        return f"Estrategia: [{fname}] -> {name}"
    return f"Estrategia: {name}"


def get_current_strategy_snapshot(
    rule_select_label: str,
    source_select_label: str,
    market: str,
    entry_type: str,
    pnl: float | None = None,
    roi: float | None = None,
) -> dict:
    """Captura os parâmetros atuais do app em um dict serializável (core + extras da regra ativa). PNL/ROI não são incluídos."""
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rule_slug = RULE_LABELS_INV.get(rule_select_label, rule_select_label)
    if rule_slug == rule_select_label and "Forecast" in str(rule_select_label):
        rule_slug = "forecast_odds"
    source_slug = SOURCE_LABELS_INV.get(source_select_label, source_select_label)
    tracks_ms = st.session_state.get("tracks_ms")
    cats_ms = st.session_state.get("cats_ms")
    bsp_low = st.session_state.get("bsp_low")
    bsp_high = st.session_state.get("bsp_high")
    strategy_name = format_strategy_name(
        rule_slug, source_slug, market, entry_type,
        tracks_ms=tracks_ms, cats_ms=cats_ms,
        bsp_low=bsp_low, bsp_high=bsp_high,
    )
    out = {
        "strategy_name": strategy_name,
        "created_at": ts,
        "rule_select_label": rule_select_label,
        "source_select_label": source_select_label,
        "market": market,
        "entry_type": entry_type,
    }
    filter_keys = list(CORE_STATE_KEYS) + list(RULE_EXTRA_KEYS.get(rule_slug, []))
    if rule_slug == "forecast_odds":
        filter_keys = [k for k in filter_keys if k != "min_total_volume"]
    for key in filter_keys:
        if key in st.session_state:
            val = st.session_state[key]
            if isinstance(val, (datetime.date, datetime.datetime)):
                out[key] = val.isoformat() if hasattr(val, "isoformat") else str(val)
            elif isinstance(val, (tuple, list)) and val and isinstance(val[0], (datetime.date, datetime.datetime)):
                out[key] = json.dumps([v.isoformat() if hasattr(v, "isoformat") else str(v) for v in val])
            elif isinstance(val, (list, tuple)):
                out[key] = json.dumps(list(val))
            elif isinstance(val, bool) and key == "only_value_bets":
                out[key] = val
            else:
                out[key] = val
    return out


def strategy_to_csv_bytes(strategy_dict: dict) -> bytes:
    """Exporta estratégia para CSV com header e 1 linha; listas em JSON, datas em ISO."""
    row = {}
    for k, v in strategy_dict.items():
        if isinstance(v, (list, tuple)):
            row[k] = json.dumps(v)
        elif hasattr(v, "isoformat"):
            row[k] = v.isoformat()
        else:
            row[k] = v
    df = pd.DataFrame([row])
    buf = io.BytesIO()
    df.to_csv(buf, index=False, encoding="utf-8")
    return buf.getvalue()


def _hash_uploaded_file(uploaded_file: Any) -> str:
    """Retorna hash SHA256 em hex do conteudo do arquivo (usa getvalue para nao consumir ponteiro)."""
    data = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    return hashlib.sha256(data).hexdigest()


# Chaves de data nao fazem parte da estrategia exportada/importada; sao sempre o filtro global do dashboard
DATE_KEYS_IGNORED_ON_IMPORT = ("date_mode", "date_start_input", "date_end_input", "date_range_slider")

CORE_STATE_KEYS = [
    "tracks_ms", "cats_ms", "subcats_ms",
    "weekdays_ms", "hour_bucket_ms",
    "trap_ms", "num_runners_ms",
    "bsp_low", "bsp_high",
    "min_total_volume",
]

RULE_EXTRA_KEYS: dict[str, List[str]] = {
    "forecast_odds": ["forecast_rank_ms", "value_ratio_min", "value_ratio_max", "only_value_bets"],
}

# Ordem estavel para export do pacote: basicos primeiro, depois resto alfabetico
_EXPORT_BASIC_ORDER = (
    ["strategy_name", "created_at", "import_filename", "rule_select_label", "source_select_label", "market", "entry_type"]
    + list(CORE_STATE_KEYS)
    + ["forecast_rank_ms", "value_ratio_min", "value_ratio_max", "only_value_bets"]
)


def strategies_list_to_csv_bytes(strategies: List[dict]) -> bytes:
    """Exporta lista de estrategias para CSV (header unico, uma linha por estrategia). Mesmo esquema do export individual. PNL/ROI não são exportados."""
    if not strategies:
        return b""
    all_keys = set()
    for s in strategies:
        all_keys.update(s.keys())
    # Excluir pnl/roi se existirem (CSVs antigos podem ter)
    all_keys.discard("pnl")
    all_keys.discard("roi")
    for k in DATE_KEYS_IGNORED_ON_IMPORT:
        all_keys.discard(k)
    ordered_basic = [c for c in _EXPORT_BASIC_ORDER if c in all_keys]
    rest = sorted(all_keys - set(ordered_basic))
    columns = ordered_basic + rest
    rows = []
    for s in strategies:
        row = {}
        for k in columns:
            if k == "strategy_name":
                v = _regen_strategy_name_from_dict(s)
            else:
                v = s.get(k)
            if isinstance(v, (list, tuple)):
                row[k] = json.dumps(v)
            elif hasattr(v, "isoformat"):
                row[k] = v.isoformat()
            else:
                row[k] = v if v is not None else ""
        rows.append(row)
    df = pd.DataFrame(rows, columns=columns)
    buf = io.BytesIO()
    df.to_csv(buf, index=False, encoding="utf-8")
    return buf.getvalue()


def _regen_strategy_name_from_dict(s: dict) -> str:
    """Regenera strategy_name a partir dos campos do dict (sem PNL/ROI). Fallback para nome existente ou 'Sem nome'."""
    rule_label = s.get("rule_select_label", "")
    source_label = s.get("source_select_label", "")
    market = s.get("market", "")
    entry_type = s.get("entry_type", "")
    if not rule_label and not source_label:
        existing = (s.get("strategy_name") or "Sem nome").strip()
        idx = existing.find("PNL:")
        if idx != -1:
            existing = existing[:idx].rstrip(" \u2022").strip()
        return existing or "Sem nome"
    rule_slug = _rule_label_to_slug(rule_label)
    if not rule_slug:
        rule_slug = rule_label
    source_slug = SOURCE_LABELS_INV.get(source_label, source_label) if source_label else "top3"
    tracks_ms = s.get("tracks_ms")
    cats_ms = s.get("cats_ms")
    if isinstance(tracks_ms, str) and tracks_ms.strip().startswith("["):
        try:
            tracks_ms = json.loads(tracks_ms)
        except (json.JSONDecodeError, TypeError):
            tracks_ms = None
    if isinstance(cats_ms, str) and cats_ms.strip().startswith("["):
        try:
            cats_ms = json.loads(cats_ms)
        except (json.JSONDecodeError, TypeError):
            cats_ms = None
    bsp_low = s.get("bsp_low")
    bsp_high = s.get("bsp_high")
    return format_strategy_name(
        rule_slug, source_slug, market, entry_type,
        tracks_ms=tracks_ms, cats_ms=cats_ms,
        bsp_low=bsp_low, bsp_high=bsp_high,
    )


def _apply_strategy_to_state(strategy_dict: dict) -> None:
    """Aplica ao session_state apenas chaves conhecidas; chamar ANTES de qualquer widget."""
    imported_rule = strategy_dict.get("rule_select_label", "")
    imported_rule_slug = _rule_label_to_slug(imported_rule)
    allowed = (
        set(["rule_select_label", "source_select_label", "market", "entry_type"])
        | set(CORE_STATE_KEYS)
        | set(RULE_EXTRA_KEYS.get(imported_rule_slug, []))
    )
    for key, value in strategy_dict.items():
        if key in DATE_KEYS_IGNORED_ON_IMPORT:
            continue
        if key not in allowed:
            continue
        if key == "only_value_bets" and isinstance(value, str):
            value = value.strip().lower() in ("true", "1", "yes")
        st.session_state[key] = value


def _make_dedup_key(df: pd.DataFrame) -> pd.Series:
    """
    Retorna uma Series de strings: chave por linha para dedup.
    key = race_time_iso|track_name|market|entry_type|target_name.
    target_name: back -> back_target_name; lay -> lay_target_name; senao back com fallback em lay.
    NA convertido para "".
    """
    if df.empty:
        return pd.Series(dtype=str)
    race = df.get("race_time_iso", pd.Series("", index=df.index)).astype(str).fillna("")
    track = df.get("track_name", pd.Series("", index=df.index)).astype(str).fillna("")
    mkt = df.get("market", pd.Series("win", index=df.index))
    if isinstance(mkt, pd.Series):
        mkt = mkt.astype(str).fillna("")
    else:
        mkt = pd.Series(str(mkt), index=df.index)
    entry = df.get("entry_type", pd.Series("", index=df.index)).astype(str).fillna("")

    back_t = df.get("back_target_name", pd.Series("", index=df.index)).astype(str).fillna("")
    lay_t = df.get("lay_target_name", pd.Series("", index=df.index)).astype(str).fillna("")
    target = pd.Series("", index=df.index)
    target[entry == "back"] = back_t[entry == "back"]
    target[entry == "lay"] = lay_t[entry == "lay"]
    other = (entry != "back") & (entry != "lay")
    target[other] = back_t[other].where(back_t[other] != "", lay_t[other])

    return race + "|" + track + "|" + mkt + "|" + entry + "|" + target


def _add_dedup_key(df: pd.DataFrame, market: str = "win") -> pd.DataFrame:
    """Adiciona coluna dedup_key para remocao de duplicatas (race|track|market|entry|target)."""
    if df.empty:
        df["dedup_key"] = pd.Series(dtype=str)
        return df
    entry = df.get("entry_type", pd.Series("", index=df.index)).astype(str)
    if "back_target_name" in df.columns and "lay_target_name" in df.columns:
        target = df.apply(lambda r: (r["back_target_name"] if r["entry_type"] == "back" else r["lay_target_name"]) if pd.notna(r.get("entry_type")) else "", axis=1)
    elif "back_target_name" in df.columns:
        target = df["back_target_name"].fillna("").astype(str)
    elif "lay_target_name" in df.columns:
        target = df["lay_target_name"].fillna("").astype(str)
    else:
        target = df.get("race_time_iso", pd.Series("", index=df.index)).astype(str)
    m = df.get("market", market)
    if isinstance(m, pd.Series):
        m = m.astype(str)
    else:
        m = str(m)
    df = df.copy()
    df["dedup_key"] = (
        df["race_time_iso"].astype(str) + "|" +
        df["track_name"].astype(str) + "|" +
        m + "|" +
        entry + "|" +
        target.astype(str)
    )
    return df


def _build_consolidated_df_by_groups(
    strategies: List[dict],
) -> Tuple[pd.DataFrame, int, int, int]:
    """
    Agrupa estrategias por (source_slug, market, rule_slug), carrega o df de signals
    de cada grupo (load_signals_enriched), aplica OR das mascaras por estrategia,
    dedup por grupo e concatena; dedup global. Retorna (df_union, total_before, total_after, overlap).
    total_before = soma dos tamanhos antes do dedup em cada grupo; total_after = len(df_union).
    """
    grouped: dict[Tuple[str, str, str, str], List[dict]] = {}
    for s in strategies:
        gk = get_group_key(s)
        grouped.setdefault(gk, []).append(s)

    frames: List[pd.DataFrame] = []
    total_before_sum = 0

    for (region, source, market, rule), strategies_in_group in grouped.items():
        try:
            signals_mtime = _get_signals_mtime(region, source, market, rule)
            df_group = load_signals_enriched(region=region, source=source, market=market, rule=rule, signals_mtime=signals_mtime)
        except FileNotFoundError:
            continue
        if df_group.empty:
            continue

        mask_group = None
        for strat in strategies_in_group:
            m = _build_mask_from_strategy(df_group, strat)
            mask_group = m if mask_group is None else (mask_group | m)

        df_group_sel = df_group[mask_group].copy() if mask_group is not None else df_group.iloc[0:0].copy()
        df_group_sel["dedup_key"] = _make_dedup_key(df_group_sel)
        before = len(df_group_sel)
        df_group_sel = df_group_sel.drop_duplicates(subset=["dedup_key"])
        total_before_sum += before
        frames.append(df_group_sel)

    if not frames:
        df_union = pd.DataFrame()
        return (df_union, 0, 0, 0)

    df_union = pd.concat(frames, ignore_index=True)
    df_union = df_union.drop_duplicates(subset=["dedup_key"])
    total_after = len(df_union)
    overlap = total_before_sum - total_after
    return (df_union, total_before_sum, total_after, overlap)
