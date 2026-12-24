"""Estratégias salvas: estado da tela, exportação e importação em CSV, nomes e consolidação."""

import io
import json
import hashlib
import datetime
from typing import Any, List, Optional, Tuple
import re

import pandas as pd
import streamlit as st

from src.horses.utils.strategy_name import format_strategy_name
from src.horses.dashboard.data import _get_signals_mtime, load_signals_enriched
from src.horses.dashboard.filters import _build_mask_from_strategy, _rule_label_to_slug


CORE_STATE_KEYS = [
    "tracks_ms", "cats_ms", "subcats_ms",
    "weekdays_ms", "hour_bucket_ms",
    "num_runners_bucket_ms",
    "bsp_low", "bsp_high",
    "min_total_volume",
]
RULE_EXTRA_KEYS: dict[str, List[str]] = {
    "lider_volume_total": ["leader_min"],
    "forecast_odds": ["forecast_rank_ms", "value_ratio_min", "value_ratio_max", "only_value_bets"],
}

DATE_KEYS_FOR_STRATEGY = ("date_start_input", "date_end_input")


def get_current_strategy_snapshot(
    rule_select_label: str,
    source_select_label: str,
    market: str,
    entry_type: str,
    provider: str,
    pnl: Optional[float] = None,
    roi: Optional[float] = None,
) -> dict:
    """
    Captura os parametros atuais do app em um dict serializavel (core + extras da regra ativa).
    PNL/ROI nao sao incluidos no CSV.
    """
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rule_slug = _rule_label_to_slug(rule_select_label)
    source_slug = "top3" if (source_select_label or "").strip() == "Top 3" else "forecast"
    tracks_ms = st.session_state.get("tracks_ms")
    cats_ms = st.session_state.get("cats_ms")
    bsp_low = st.session_state.get("bsp_low")
    bsp_high = st.session_state.get("bsp_high")
    strategy_name = format_strategy_name(
        rule_slug, source_slug, market, entry_type,
        tracks_ms=tracks_ms, cats_ms=cats_ms,
        bsp_low=bsp_low, bsp_high=bsp_high,
    )
    out: dict[str, Any] = {
        "strategy_name": strategy_name,
        "created_at": ts,
        "rule_select_label": rule_select_label,
        "source_select_label": source_select_label,
        "provider": provider,
        "market": market,
        "entry_type": entry_type,
    }
    filter_keys = list(CORE_STATE_KEYS) + list(RULE_EXTRA_KEYS.get(rule_slug, []))
    if rule_slug == "forecast_odds":
        filter_keys = [k for k in filter_keys if k != "min_total_volume"]
    for key in list(DATE_KEYS_FOR_STRATEGY) + filter_keys:
        if key not in st.session_state:
            continue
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
    """Exporta estrategia para CSV com header e 1 linha; listas em JSON, datas em ISO."""
    row: dict[str, Any] = {}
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


def _is_likely_statement_csv(raw: bytes) -> bool:
    """Guard: se parecer statement (Back, Market P/L etc.), nao tratar como estrategia."""
    if not raw or len(raw) < 50:
        return False
    try:
        first = raw[:200].decode("utf-8", errors="ignore")
    except Exception:
        return False
    return "Market P/L" in first or (first.strip().startswith("Back") and "stake" in first.lower())


def parse_strategies_csv(uploaded_file: Any) -> List[dict]:
    """
    Le CSV e devolve lista de dicts; colunas que parecem JSON sao parseadas.
    Exemplo de CSV exportado (colunas): strategy_name,created_at,rule_select_label,source_select_label,
    provider,market,entry_type,date_start_input,date_end_input,tracks_ms,cats_ms,subcats_ms,weekdays_ms,
    hour_bucket_ms,num_runners_bucket_ms,bsp_low,bsp_high,min_total_volume,leader_min,forecast_rank_ms,
    value_ratio_min,value_ratio_max,only_value_bets
    """
    if uploaded_file is None:
        return []
    raw = uploaded_file.read() if hasattr(uploaded_file, "read") else b""
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    if _is_likely_statement_csv(raw):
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
    first_row = df.columns.tolist() if len(df.columns) > 0 else []
    strategy_like = any(
        str(c).strip() in ("rule_select_label", "source_select_label", "market", "entry_type", "strategy_name", "provider")
        for c in first_row
    )
    if not strategy_like and len(first_row) >= 1:
        first_cell = str(first_row[0]).strip() if first_row else ""
        if first_cell in ("Back", "Market P/L"):
            return []
    out: List[dict] = []
    for _, row in df.iterrows():
        d: dict[str, Any] = {}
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
            s2 = re.split(r"\s*[\u2022*]\s*PNL:\s*", s, maxsplit=1)[0]
            d["strategy_name"] = s2.rstrip(" \u2022*").strip()
        out.append(d)
    return out


def _apply_strategy_to_state(strategy_dict: dict) -> None:
    """Aplica ao session_state apenas chaves conhecidas; chamar ANTES de qualquer widget."""
    imported_rule_label = strategy_dict.get("rule_select_label", "")
    imported_rule_slug = _rule_label_to_slug(imported_rule_label)
    if imported_rule_slug == "forecast_odds":
        strategy_dict = dict(strategy_dict)
        strategy_dict["source_select_label"] = "Forecast"
    allowed = (
        {"rule_select_label", "source_select_label", "provider", "market", "entry_type"}
        | set(CORE_STATE_KEYS)
        | set(RULE_EXTRA_KEYS.get(imported_rule_slug, []))
        | set(DATE_KEYS_FOR_STRATEGY)
    )
    for key, value in strategy_dict.items():
        if key not in allowed:
            continue
        if key == "only_value_bets" and isinstance(value, str):
            value = value.strip().lower() in ("true", "1", "yes")
        if key in DATE_KEYS_FOR_STRATEGY and isinstance(value, str):
            parsed = pd.to_datetime(value, errors="coerce")
            if pd.notna(parsed):
                value = parsed.date() if hasattr(parsed, "date") else value
        if key == "rule_select_label":
            st.session_state["horse_rule_select_label"] = value
        elif key == "source_select_label":
            st.session_state["horse_source_select_label"] = value
        elif key == "provider":
            st.session_state["provider"] = value
        else:
            st.session_state[key] = value


def _hash_uploaded_file(uploaded_file: Any) -> str:
    """Retorna hash SHA256 em hex do conteudo do arquivo."""
    data = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    return hashlib.sha256(data).hexdigest()


DATE_KEYS_IGNORED_ON_IMPORT = ("date_mode", "date_start_input", "date_end_input", "date_range_slider")

_EXPORT_BASIC_ORDER = (
    ["strategy_name", "created_at", "import_filename", "rule_select_label", "source_select_label", "provider", "market", "entry_type"]
    + list(CORE_STATE_KEYS)
    + ["leader_min", "forecast_rank_ms", "value_ratio_min", "value_ratio_max", "only_value_bets"]
)


def strategies_list_to_csv_bytes(strategies: List[dict]) -> bytes:
    """Exporta lista de estrategias para CSV (uma linha por estrategia)."""
    if not strategies:
        return b""
    all_keys = set()
    for s in strategies:
        all_keys.update(s.keys())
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
    """Regenera strategy_name a partir dos campos do dict (sem PNL/ROI)."""
    rule_label = s.get("rule_select_label", "")
    source_label = s.get("source_select_label", "")
    market = s.get("market", "")
    entry_type = s.get("entry_type", "")
    if not rule_label and not source_label:
        existing = (s.get("strategy_name") or "Sem nome").strip()
        idx = existing.find("PNL:")
        if idx != -1:
            existing = existing[:idx].rstrip(" \u2022*").strip()
        return existing or "Sem nome"
    rule_slug = _rule_label_to_slug(rule_label)
    if not rule_slug:
        rule_slug = rule_label
    source_slug = "top3" if (source_label or "").strip() == "Top 3" else "forecast"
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


def get_group_key(strategy_dict: dict) -> Tuple[str, str, str, str]:
    """Extrai (source_slug, market, rule_slug, provider) de um strategy_dict."""
    source_val = strategy_dict.get("source_select_label", "Top 3")
    market_val = strategy_dict.get("market", "win")
    rule_val = strategy_dict.get("rule_select_label", "")
    rule_slug = _rule_label_to_slug(rule_val) if rule_val else "terceiro_queda50"
    source_slug = "top3" if (str(source_val or "").strip() == "Top 3") else "forecast"
    provider = strategy_dict.get("provider", "timeform")
    if rule_slug == "forecast_odds":
        provider = "timeform"
    return (source_slug, market_val, rule_slug, provider)


def _shorten_filename(name: Optional[str], max_len: int = 55) -> str:
    """Encurta nome de arquivo preservando extensao."""
    if not name or not (name := name.strip()):
        return ""
    if len(name) <= max_len:
        return name
    if "." in name:
        base, ext = name.rsplit(".", 1)
        ext = "." + ext
    else:
        base, ext = name, ""
    available = max_len - len(ext) - 3
    if available <= 0:
        return name[:max_len]
    prefix_len = available // 2
    suffix_len = available - prefix_len
    return f"{base[:prefix_len]}...{base[-suffix_len:]}{ext}"


def _format_strategy_line(strategy_dict: dict, tail: str = "") -> str:
    """Formata uma linha em markdown: [import_filename] -> strategy_name."""
    fname = (strategy_dict.get("import_filename") or "").strip()
    sname = (strategy_dict.get("strategy_name") or "Sem nome").strip()
    if fname:
        fname = _shorten_filename(fname)
    prefix = f"[{fname}] -> " if fname else ""
    return f"{prefix}**{sname}**"


def _visualize_label(strategy_dict: dict) -> str:
    """Label da opcao 'Visualizar' para uma estrategia consolidada."""
    name = (strategy_dict.get("strategy_name") or "Sem nome").strip()
    fname = (strategy_dict.get("import_filename") or "").strip()
    if fname:
        fname = _shorten_filename(fname)
        return f"Estrategia: [{fname}] -> {name}"
    return f"Estrategia: {name}"


def _make_dedup_key(df: pd.DataFrame) -> pd.Series:
    """Chave por linha para dedup: race_time_iso|track_name|market|entry_type|target_name."""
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


def _build_consolidated_df_by_groups(strategies: List[dict]) -> Tuple[pd.DataFrame, int, int, int]:
    """Agrupa estrategias por (source, market, rule, provider), carrega signals, aplica OR das mascaras, dedup. Retorna (df_union, total_before, total_after, overlap)."""
    grouped: dict[Tuple[str, str, str, str], List[dict]] = {}
    for s in strategies:
        gk = get_group_key(s)
        grouped.setdefault(gk, []).append(s)

    frames: List[pd.DataFrame] = []
    total_before_sum = 0
    for (source, market, rule, provider), strategies_in_group in grouped.items():
        try:
            signals_mtime = _get_signals_mtime(source, market, rule, provider)
            df_group, _ = load_signals_enriched(source=source, market=market, rule=rule, provider=provider, signals_mtime=signals_mtime)
        except Exception:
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
        return (pd.DataFrame(), 0, 0, 0)
    df_union = pd.concat(frames, ignore_index=True)
    df_union = df_union.drop_duplicates(subset=["dedup_key"])
    total_after = len(df_union)
    overlap = total_before_sum - total_after
    return (df_union, total_before_sum, total_after, overlap)
