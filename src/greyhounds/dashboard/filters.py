"""Filtros da tela e a máscara que aplica uma estratégia salva aos sinais."""

import datetime
import json
from typing import List
import re

import pandas as pd

from src.greyhounds.config import RULE_LABELS_INV
from src.greyhounds.utils.text import normalize_track_name
from src.core.strategy_filters import compute_hour_bucket_series as _compute_hour_bucket_series
from src.greyhounds.dashboard.data import _RACE_TIME_ISO_FORMAT, _build_category_index


def _get_dates_in_range_from_state(df: pd.DataFrame, session_state: dict) -> List[str]:
    """Calcula dates_in_range a partir de session_state (sem renderizar widgets)."""
    raw_date_values = df["date"].dropna().astype(str).unique().tolist()
    parsed_dates = []
    for date_str in raw_date_values:
        parsed = pd.to_datetime(date_str, errors="coerce")
        if pd.notna(parsed):
            parsed_dates.append((date_str, parsed.date()))
    parsed_dates.sort(key=lambda item: item[1])
    if not parsed_dates:
        return sorted(raw_date_values) if raw_date_values else []
    min_date = parsed_dates[0][1]
    max_date = parsed_dates[-1][1]

    def _norm_dt(value: object, fallback: datetime.date) -> datetime.date:
        if isinstance(value, pd.Timestamp):
            return value.to_pydatetime().date()
        if isinstance(value, datetime.datetime):
            return value.date()
        if isinstance(value, datetime.date):
            return value
        if isinstance(value, str):
            p = pd.to_datetime(value, errors="coerce")
            if pd.notna(p):
                return p.date()
        return fallback

    date_start_key = "date_start_input"
    date_end_key = "date_end_input"
    stored_start = _norm_dt(session_state.get(date_start_key, min_date), min_date)
    stored_end = _norm_dt(session_state.get(date_end_key, max_date), max_date)
    sanitized_start = max(min_date, min(stored_start, max_date))
    sanitized_end = max(min_date, min(stored_end, max_date))
    if sanitized_start > sanitized_end:
        sanitized_end = sanitized_start

    active_mode = session_state.get("date_mode", "Calendário")
    if active_mode == "Barra":
        slider_key = "date_range_slider"
        default_slider = (
            datetime.datetime.combine(sanitized_start, datetime.time.min),
            datetime.datetime.combine(sanitized_end, datetime.time.min),
        )
        current = session_state.get(slider_key, default_slider)
        if isinstance(current, (tuple, list)) and len(current) == 2:
            start_norm = current[0]
            end_norm = current[1]
            if isinstance(start_norm, pd.Timestamp):
                start_norm = start_norm.to_pydatetime()
            if isinstance(end_norm, pd.Timestamp):
                end_norm = end_norm.to_pydatetime()
            if isinstance(start_norm, datetime.date) and not isinstance(start_norm, datetime.datetime):
                start_norm = datetime.datetime.combine(start_norm, datetime.time.min)
            if isinstance(end_norm, datetime.date) and not isinstance(end_norm, datetime.datetime):
                end_norm = datetime.datetime.combine(end_norm, datetime.time.min)
            slider_min_dt = datetime.datetime.combine(min_date, datetime.time.min)
            slider_max_dt = datetime.datetime.combine(max_date, datetime.time.min)
            start_norm = max(slider_min_dt, min(start_norm, slider_max_dt))
            end_norm = max(slider_min_dt, min(end_norm, slider_max_dt))
            if start_norm > end_norm:
                end_norm = start_norm
            range_start = start_norm.date()
            range_end = end_norm.date()
        else:
            range_start, range_end = sanitized_start, sanitized_end
    else:
        range_start, range_end = sanitized_start, sanitized_end

    range_start = max(min_date, range_start)
    range_end = min(max_date, range_end)
    if range_start > range_end:
        range_end = range_start
    return [d for d, parsed in parsed_dates if range_start <= parsed <= range_end]


def _apply_filters_to_df_filtered(
    df_filtered: pd.DataFrame,
    session_state: dict,
    rule: str,
    entry_type: str,
) -> pd.DataFrame:
    """Aplica os mesmos filtros que o dashboard (sem widgets). Retorna filt."""
    filt = df_filtered.copy()
    volume_key = "min_total_volume"
    min_total_volume = float(session_state.get(volume_key, 2000.0))
    volume_series = pd.to_numeric(filt.get("total_matched_volume", pd.Series(dtype=float)), errors="coerce")
    filt = filt[volume_series.fillna(0.0) >= min_total_volume]

    if "trap_ms" in session_state:
        sel_traps = session_state["trap_ms"]
        if sel_traps:
            trap_series_filt = pd.to_numeric(filt.get("trap_number", pd.Series(dtype=float)), errors="coerce").astype("Int64")
            filt = filt[trap_series_filt.isin(sel_traps)]
        else:
            filt = filt.iloc[0:0]

    if ("category" not in filt.columns or "category_token" not in filt.columns) and not filt.empty:
        cat_index = _build_category_index()
        filt = filt.copy()
        filt["_key_track"] = filt["track_name"].astype(str).map(normalize_track_name)
        filt["_key_race"] = filt["race_time_iso"].astype(str)
        def _cat_letter(r: pd.Series) -> str:
            val = cat_index.get((str(r["_key_track"]), str(r["_key_race"])), {})
            return (val or {}).get("letter", "")

        def _cat_token(r: pd.Series) -> str:
            val = cat_index.get((str(r["_key_track"]), str(r["_key_race"])), {})
            return (val or {}).get("token", "")

        filt["category"] = filt.apply(_cat_letter, axis=1)
        filt["category_token"] = filt.apply(_cat_token, axis=1)
    cat_letters = sorted([c for c in filt["category"].dropna().unique().tolist() if isinstance(c, str) and c]) if not filt.empty and "category" in filt.columns else []
    sub_tokens = []
    if "category_token" in filt.columns and not filt.empty:
        sel_cats_state = session_state.get("cats_ms") if "cats_ms" in session_state else session_state.get("sel_cats")
        token_source = filt[filt["category"].isin(sel_cats_state)] if sel_cats_state and "category" in filt.columns else filt
        raw_tokens = [t for t in token_source["category_token"].dropna().astype(str).unique().tolist() if isinstance(t, str) and t]
        def _sub_sort(tok: str) -> tuple:
            m = re.match(r"^([A-Z]+)(\d+)$", str(tok))
            if m:
                return (m.group(1), int(m.group(2)))
            m2 = re.match(r"^([A-Z]+)", str(tok))
            return ((m2.group(1) if m2 else str(tok)), 0)
        sub_tokens = sorted(raw_tokens, key=_sub_sort)

    wd_names = {0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sab", 6: "Dom"}
    sel_weekdays_nums = [num for num, label in wd_names.items() if label in session_state.get("weekdays_ms", [])]
    if sel_weekdays_nums is not None and sel_weekdays_nums:
        if "race_time_iso" in filt.columns and not filt.empty:
            ts_filt = pd.to_datetime(filt["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
            filt = filt[ts_filt.dt.weekday.isin(sel_weekdays_nums)]
        else:
            filt = filt.iloc[0:0]

    sel_hour_buckets = session_state.get("hour_bucket_ms", None)
    if sel_hour_buckets:
        if "race_time_iso" in filt.columns and not filt.empty:
            hb_filt = _compute_hour_bucket_series(filt["race_time_iso"])
            filt = filt[hb_filt.isin(sel_hour_buckets)]
        else:
            filt = filt.iloc[0:0]

    if "num_runners_ms" in session_state or "sel_num_runners" in session_state:
        sel_nr = session_state.get("num_runners_ms") if "num_runners_ms" in session_state else session_state.get("sel_num_runners")
        if sel_nr and "num_runners" in filt.columns:
            filt = filt[filt["num_runners"].isin(sel_nr)]
        else:
            filt = filt.iloc[0:0]

    if rule == "lider_volume_total":
        leader_min = float(session_state.get("leader_min", 50.0))
        if "leader_volume_share_pct" in filt.columns:
            filt = filt[filt["leader_volume_share_pct"].fillna(0) >= leader_min]

    if rule == "forecast_odds":
        if "forecast_rank" in filt.columns:
            filt["forecast_rank"] = pd.to_numeric(filt["forecast_rank"], errors="coerce")
        if "value_ratio" in filt.columns:
            filt["value_ratio"] = pd.to_numeric(filt["value_ratio"], errors="coerce")
        sel_ranks = session_state.get("forecast_rank_ms", None)
        if sel_ranks and "forecast_rank" in filt.columns:
            filt = filt[filt["forecast_rank"].isin(sel_ranks)]
        vr_min = float(session_state.get("value_ratio_min", 0.0))
        vr_max = float(session_state.get("value_ratio_max", 1.0))
        if "value_ratio" in filt.columns:
            filt = filt[filt["value_ratio"].fillna(float("nan")).between(vr_min, vr_max)]
        if session_state.get("only_value_bets", False) and "value_ratio" in filt.columns:
            filt = filt[filt["value_ratio"].fillna(0.0) >= 1.0]

    if "tracks_ms" in session_state:
        sel_tracks = session_state["tracks_ms"]
        if sel_tracks and "track_name" in filt.columns:
            filt = filt[filt["track_name"].isin(sel_tracks)]
        else:
            filt = filt.iloc[0:0]
    if rule == "terceiro_queda50" and "pct_diff_second_vs_third" in filt.columns:
        filt = filt[filt["pct_diff_second_vs_third"].fillna(0) > 50.0]

    bsp_low = float(session_state.get("bsp_low", 1.01))
    bsp_high = float(session_state.get("bsp_high", 100.0))
    if entry_type == "both":
        filt = filt[
            ((filt["entry_type"] == "lay") & (filt["lay_target_bsp"].between(bsp_low, bsp_high))) |
            ((filt["entry_type"] == "back") & (filt["back_target_bsp"].between(bsp_low, bsp_high)))
        ]
    else:
        bsp_col = "lay_target_bsp" if entry_type == "lay" else "back_target_bsp"
        if bsp_col in filt.columns:
            filt = filt[(filt[bsp_col] >= bsp_low) & (filt[bsp_col] <= bsp_high)]

    if cat_letters and ("cats_ms" in session_state or "sel_cats" in session_state):
        sel_cats = session_state.get("cats_ms") if "cats_ms" in session_state else session_state.get("sel_cats")
        if sel_cats and "category" in filt.columns:
            filt = filt[filt["category"].isin(sel_cats)]
        else:
            filt = filt.iloc[0:0]

    if sub_tokens and ("subcats_ms" in session_state or "sel_subcats" in session_state):
        sel_subcats = session_state.get("subcats_ms") if "subcats_ms" in session_state else session_state.get("sel_subcats")
        if sel_subcats and "category_token" in filt.columns:
            filt = filt[filt["category_token"].isin(sel_subcats)]
        else:
            filt = filt.iloc[0:0]

    if entry_type != "both" and "entry_type" in filt.columns:
        filt = filt[filt["entry_type"] == entry_type]

    return filt


def _rule_label_to_slug(rule_label: str) -> str:
    """Converte label da regra para slug (ex: Forecast Odds (Timeform) -> forecast_odds)."""
    if not rule_label:
        return ""
    slug = RULE_LABELS_INV.get(rule_label, rule_label)
    if slug == rule_label and "Forecast" in str(rule_label):
        return "forecast_odds"
    return slug


def _strategy_list(d: dict, key: str):
    """Extrai lista do strategy dict (pode vir como list ou JSON string)."""
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, list):
        return v if v else None
    if isinstance(v, str) and v.strip().startswith("["):
        try:
            return json.loads(v)
        except (json.JSONDecodeError, TypeError):
            return None
    return None


def _build_mask_from_strategy(df: pd.DataFrame, strategy_dict: dict) -> pd.Series:
    """Mascara booleana: True onde a linha atende aos filtros do strategy_dict. Falta de chave = sem filtro."""
    if df.empty:
        return pd.Series(dtype=bool)
    mask = pd.Series(True, index=df.index)
    work = df.copy()
    rule_slug_early = _rule_label_to_slug(strategy_dict.get("rule_select_label", ""))

    entry_raw = strategy_dict.get("entry_type")
    entry = str(entry_raw).strip().lower() if entry_raw is not None else ""

    # Filtro por entry_type: both/ambos/vazio = nao restringe; back/lay = restringe
    if entry in ("back", "lay") and "entry_type" in df.columns:
        entry_series = df["entry_type"].astype(str).str.strip().str.lower()
        mask &= (entry_series == entry).fillna(False)

    # Datas nao vêm do strategy_dict; o consolidado usa o filtro global do dashboard (df já filtrado por data)

    # Volume
    min_vol = strategy_dict.get("min_total_volume")
    if min_vol is not None and "total_matched_volume" in df.columns:
        vol = pd.to_numeric(df["total_matched_volume"], errors="coerce").fillna(0.0)
        try:
            mask &= vol >= float(min_vol)
        except (TypeError, ValueError):
            pass

    # Pistas
    tracks = _strategy_list(strategy_dict, "tracks_ms")
    if tracks and "track_name" in df.columns:
        mask &= df["track_name"].astype(str).isin([str(t) for t in tracks])

    # Traps
    traps = _strategy_list(strategy_dict, "trap_ms")
    if traps is not None and "trap_number" in df.columns:
        trap_series = pd.to_numeric(df["trap_number"], errors="coerce").astype("Int64")
        if traps:
            mask &= trap_series.isin([int(t) for t in traps]).fillna(False)
        else:
            mask &= pd.Series(False, index=df.index)

    # Categoria: enriquecer se faltar
    if "category" not in work.columns or "category_token" not in work.columns:
        if "track_name" in work.columns and "race_time_iso" in work.columns:
            cat_index = _build_category_index()
            work["_key_track"] = work["track_name"].astype(str).map(normalize_track_name)
            work["_key_race"] = work["race_time_iso"].astype(str)
            keys_series = pd.Series(list(zip(work["_key_track"], work["_key_race"])), index=work.index)
            work["category"] = keys_series.map(lambda k: (cat_index.get(k, {}) or {}).get("letter", "")).fillna("").astype(str)
            work["category_token"] = keys_series.map(lambda k: (cat_index.get(k, {}) or {}).get("token", "")).fillna("").astype(str)

    # Weekdays
    weekdays_ms = _strategy_list(strategy_dict, "weekdays_ms")
    if weekdays_ms and "race_time_iso" in work.columns:
        wd_names = {"Seg": 0, "Ter": 1, "Qua": 2, "Qui": 3, "Sex": 4, "Sab": 5, "Dom": 6}
        sel_nums = [wd_names.get(str(w), w) for w in weekdays_ms if isinstance(w, (int, str)) and (isinstance(w, int) or str(w) in wd_names)]
        if sel_nums:
            ts_filt = pd.to_datetime(work["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
            wd_filt = ts_filt.dt.weekday
            mask &= wd_filt.isin(sel_nums).fillna(False)

    # Hour bucket
    hb = _strategy_list(strategy_dict, "hour_bucket_ms")
    if hb and "race_time_iso" in work.columns:
        bucket_series = _compute_hour_bucket_series(work["race_time_iso"])
        mask &= bucket_series.isin(hb).fillna(False)

    # Num runners
    nr = _strategy_list(strategy_dict, "num_runners_ms")
    if nr is not None and "num_runners" in work.columns:
        nr_series = pd.to_numeric(work["num_runners"], errors="coerce")
        if nr:
            mask &= nr_series.isin([int(x) for x in nr]).fillna(False)
        else:
            mask &= pd.Series(False, index=df.index)

    # BSP: back_target_bsp / lay_target_bsp; entry both/ambos = (back between) OR (lay between)
    bsp_low = strategy_dict.get("bsp_low")
    bsp_high = strategy_dict.get("bsp_high")
    back_col = "back_target_bsp"
    lay_col = "lay_target_bsp"
    if bsp_low is not None and bsp_high is not None:
        try:
            low, high = float(bsp_low), float(bsp_high)
            has_back = back_col in work.columns
            has_lay = lay_col in work.columns
            if entry == "back" and has_back:
                bsp_ser = pd.to_numeric(work[back_col], errors="coerce")
                mask &= ((bsp_ser >= low) & (bsp_ser <= high)).fillna(False)
            elif entry == "lay" and has_lay:
                bsp_ser = pd.to_numeric(work[lay_col], errors="coerce")
                mask &= ((bsp_ser >= low) & (bsp_ser <= high)).fillna(False)
            elif entry in ("both", "ambos", ""):
                part_back = (pd.to_numeric(work[back_col], errors="coerce") >= low) & (pd.to_numeric(work[back_col], errors="coerce") <= high) if has_back else pd.Series(False, index=df.index)
                part_lay = (pd.to_numeric(work[lay_col], errors="coerce") >= low) & (pd.to_numeric(work[lay_col], errors="coerce") <= high) if has_lay else pd.Series(False, index=df.index)
                if has_back and has_lay:
                    mask &= (part_back | part_lay).fillna(False)
                elif has_back:
                    mask &= part_back.fillna(False)
                elif has_lay:
                    mask &= part_lay.fillna(False)
        except (TypeError, ValueError):
            pass

    # Categorias
    cats = _strategy_list(strategy_dict, "cats_ms")
    if cats and "category" in work.columns:
        mask &= work["category"].astype(str).isin([str(c) for c in cats])

    # Subcategorias
    subcats = _strategy_list(strategy_dict, "subcats_ms")
    if subcats and "category_token" in work.columns:
        mask &= work["category_token"].astype(str).isin([str(s) for s in subcats])

    rule_slug = rule_slug_early

    # Filtros extras da regra forecast_odds (mesma logica do modo normal)
    if rule_slug == "forecast_odds":
        ranks = _strategy_list(strategy_dict, "forecast_rank_ms")
        vmin = strategy_dict.get("value_ratio_min")
        vmax = strategy_dict.get("value_ratio_max")
        only_value = strategy_dict.get("only_value_bets")
        if isinstance(only_value, str):
            only_value = only_value.strip().lower() in ("true", "1", "yes")

        if ranks and "forecast_rank" in df.columns:
            try:
                rank_series = pd.to_numeric(df["forecast_rank"], errors="coerce")
                rank_ints = [int(x) for x in ranks if x is not None]
                if rank_ints:
                    mask &= rank_series.isin(rank_ints).fillna(False)
            except (TypeError, ValueError):
                pass
        if vmin is not None and vmax is not None and "value_ratio" in df.columns:
            try:
                vr = pd.to_numeric(df["value_ratio"], errors="coerce").fillna(float("nan"))
                mask &= vr.between(float(vmin), float(vmax)).fillna(False)
            except (TypeError, ValueError):
                pass
        if only_value and "value_ratio" in df.columns:
            try:
                vr_fill = pd.to_numeric(df["value_ratio"], errors="coerce").fillna(0.0)
                mask &= (vr_fill >= 1.0).fillna(False)
            except (TypeError, ValueError):
                pass

    return mask.reindex(df.index, fill_value=False).fillna(False)
