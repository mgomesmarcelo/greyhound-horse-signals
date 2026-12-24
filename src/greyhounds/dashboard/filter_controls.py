"""Controles de filtro da tela, na ordem em que aparecem, e a aplicação deles aos sinais."""

import datetime
import math
import re

import pandas as pd
import streamlit as st

from src.greyhounds.utils.text import normalize_track_name
from scripts.greyhounds.stop_loss import apply_daily_stop_loss
from src.greyhounds.dashboard.data import (
    _RACE_TIME_ISO_FORMAT,
    _build_category_index,
    _get_signals_mtime,
    load_signals_enriched,
)
from src.greyhounds.dashboard.filters import _build_mask_from_strategy
from src.greyhounds.dashboard.strategies import (
    _build_consolidated_df_by_groups,
    get_group_key,
    _make_dedup_key,
    _visualize_label,
)


def _compute_hour_bucket(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, format=_RACE_TIME_ISO_FORMAT, errors="coerce")
    minutes = ts.dt.hour * 60 + ts.dt.minute
    bucket = pd.Series(index=series.index, dtype="object")
    bucket[(minutes >= 0) & (minutes <= 4 * 60 - 1)] = "00:00-03:59"
    bucket[(minutes >= 4 * 60) & (minutes <= 8 * 60 - 1)] = "04:00-07:59"
    bucket[(minutes >= 8 * 60) & (minutes <= 12 * 60)] = "08:00-12:00"
    bucket[(minutes >= 12 * 60 + 1) & (minutes <= 16 * 60)] = "12:01-16:00"
    bucket[(minutes >= 16 * 60 + 1) & (minutes <= 20 * 60)] = "16:01-20:00"
    bucket[(minutes >= 20 * 60 + 1)] = "20:01-23:59"
    return bucket


def render_date_filters(df, is_consolidated):
    """Filtro de datas, por calendário ou por barra."""
    raw_date_values = df["date"].dropna().astype(str).unique().tolist()
    parsed_dates = []
    for date_str in raw_date_values:
        parsed = pd.to_datetime(date_str, errors="coerce")
        if pd.notna(parsed):
            parsed_dates.append((date_str, parsed.date()))
    parsed_dates.sort(key=lambda item: item[1])

    date_start_key = "date_start_input"
    date_end_key = "date_end_input"

    if parsed_dates:
        min_date = parsed_dates[0][1]
        max_date = parsed_dates[-1][1]

        def _normalize_date_value(value: object, fallback: datetime.date) -> datetime.date:
            if isinstance(value, pd.Timestamp):
                return value.to_pydatetime().date()
            if isinstance(value, datetime.datetime):
                return value.date()
            if isinstance(value, datetime.date):
                return value
            if isinstance(value, str):
                parsed_value = pd.to_datetime(value, errors="coerce")
                if pd.notna(parsed_value):
                    return parsed_value.date()
            return fallback

        stored_start = _normalize_date_value(st.session_state.get(date_start_key, min_date), min_date)
        stored_end = _normalize_date_value(st.session_state.get(date_end_key, max_date), max_date)

        sanitized_start = max(min_date, min(stored_start, max_date))
        sanitized_end = max(min_date, min(stored_end, max_date))
        if sanitized_start > sanitized_end:
            sanitized_end = sanitized_start

        if st.session_state.get(date_start_key) != sanitized_start:
            st.session_state[date_start_key] = sanitized_start
        if st.session_state.get(date_end_key) != sanitized_end:
            st.session_state[date_end_key] = sanitized_end

        mode_options = ["Calendário", "Barra"]
        default_mode = st.session_state.get("date_mode", "Calendário")
        active_mode = st.radio(
            "Modo de seleção de datas",
            mode_options,
            horizontal=True,
            index=0 if default_mode != "Barra" else 1,
            key="date_mode_selector",
            disabled=is_consolidated,
        )
        st.session_state["date_mode"] = active_mode

        start_col, end_col = st.columns(2)
        with start_col:
            start_selected = st.date_input(
                "Data inicial",
                min_value=min_date,
                max_value=max_date,
                key=date_start_key,
                disabled=(active_mode == "Barra") or is_consolidated,
            )
        with end_col:
            end_selected = st.date_input(
                "Data final",
                min_value=min_date,
                max_value=max_date,
                key=date_end_key,
                disabled=(active_mode == "Barra") or is_consolidated,
            )

        # Faixa inicial derivada do calendário (default)
        range_start = min(start_selected, end_selected)
        range_end = max(start_selected, end_selected)

        slider_key = "date_range_slider"
        slider_min_dt = datetime.datetime.combine(min_date, datetime.time.min)
        slider_max_dt = datetime.datetime.combine(max_date, datetime.time.min)
        default_slider_value = (
            datetime.datetime.combine(range_start, datetime.time.min),
            datetime.datetime.combine(range_end, datetime.time.min),
        )

        # Valor do slider: session_state como unica fonte; clamp antes do widget
        current_slider_value = st.session_state.get(slider_key, default_slider_value)
        if not isinstance(current_slider_value, (tuple, list)) or len(current_slider_value) != 2:
            current_slider_value = default_slider_value
        else:
            start_norm = current_slider_value[0]
            end_norm = current_slider_value[1]
            if isinstance(start_norm, pd.Timestamp):
                start_norm = start_norm.to_pydatetime()
            if isinstance(end_norm, pd.Timestamp):
                end_norm = end_norm.to_pydatetime()
            if isinstance(start_norm, datetime.date) and not isinstance(start_norm, datetime.datetime):
                start_norm = datetime.datetime.combine(start_norm, datetime.time.min)
            if isinstance(end_norm, datetime.date) and not isinstance(end_norm, datetime.datetime):
                end_norm = datetime.datetime.combine(end_norm, datetime.time.min)
            if not isinstance(start_norm, datetime.datetime):
                start_norm = default_slider_value[0]
            if not isinstance(end_norm, datetime.datetime):
                end_norm = default_slider_value[1]
            start_norm = max(slider_min_dt, min(start_norm, slider_max_dt))
            end_norm = max(slider_min_dt, min(end_norm, slider_max_dt))
            if start_norm > end_norm:
                end_norm = start_norm
            current_slider_value = (start_norm, end_norm)
        st.session_state[slider_key] = current_slider_value

        slider_start_dt, slider_end_dt = st.slider(
            "Intervalo de datas (barra)",
            min_value=slider_min_dt,
            max_value=slider_max_dt,
            format="YYYY-MM-DD",
            key=slider_key,
            disabled=(active_mode == "Calendário") or is_consolidated,
        )
        slider_start_date = slider_start_dt.date()
        slider_end_date = slider_end_dt.date()

        # Faixas derivadas de cada modo
        cal_range_start = min(start_selected, end_selected)
        cal_range_end = max(start_selected, end_selected)
        bar_range_start = slider_start_date
        bar_range_end = slider_end_date

        # Modo ativo decide qual faixa usar
        if active_mode == "Barra":
            range_start, range_end = bar_range_start, bar_range_end
        else:
            range_start, range_end = cal_range_start, cal_range_end

        range_start = max(min_date, range_start)
        range_end = min(max_date, range_end)
        if range_start > range_end:
            range_end = range_start
    else:
        range_start = range_end = None


def render_track_filter(df_filtered, is_consolidated):
    """Filtro de pistas."""
    tracks = sorted(df_filtered["track_name"].dropna().unique().tolist())
    tb1, tb2, _ = st.columns([1, 1, 2])
    with tb1:
        st.button(
            "Todos",
            key="tracks_all",
            on_click=lambda: st.session_state.update({"tracks_ms": list(tracks)}),
            disabled=is_consolidated,
        )
    with tb2:
        st.button(
            "Limpar",
            key="tracks_none",
            on_click=lambda: st.session_state.update({"tracks_ms": []}),
            disabled=is_consolidated,
        )
    if "tracks_ms" not in st.session_state:
        st.session_state["tracks_ms"] = list(tracks)
    else:
        existing_tracks = st.session_state["tracks_ms"]
        sanitized_tracks = [t for t in existing_tracks if t in tracks]
        if not sanitized_tracks and existing_tracks:
            sanitized_tracks = list(tracks)
        st.session_state["tracks_ms"] = sanitized_tracks
    sel_tracks = st.multiselect("Pistas", tracks, key="tracks_ms", disabled=is_consolidated)
    return sel_tracks


def render_bsp_volume_filters(df_filtered, entry_type, is_consolidated):
    """Filtros de faixa de BSP alvo e de volume total negociado mínimo."""
    if entry_type == "lay":
        bsp_col = "lay_target_bsp"
        base_df_for_bsp = df_filtered[df_filtered["entry_type"] == "lay"]
    elif entry_type == "back":
        bsp_col = "back_target_bsp"
        base_df_for_bsp = df_filtered[df_filtered["entry_type"] == "back"]
    else:
        # ambos: usa faixa unificada
        bsp_col = None
        base_df_for_bsp = df_filtered
    if entry_type == "both":
        if base_df_for_bsp.empty:
            bsp_min, bsp_max = 1.01, 100.0
        elif "lay_target_bsp" not in base_df_for_bsp.columns or "back_target_bsp" not in base_df_for_bsp.columns:
            bsp_min, bsp_max = 1.01, 100.0
        else:
            combined_bsp = base_df_for_bsp[["lay_target_bsp", "back_target_bsp"]]
            if combined_bsp.dropna(how="all").empty:
                bsp_min, bsp_max = 1.01, 100.0
            else:
                bsp_min = float(combined_bsp.min().min())
                bsp_max = float(combined_bsp.max().max())
    else:
        if base_df_for_bsp.empty:
            bsp_min = 1.01
            bsp_max = 100.0
        else:
            bsp_min = float(base_df_for_bsp[bsp_col].min())
            bsp_max = float(base_df_for_bsp[bsp_col].max())
    if not math.isfinite(bsp_min):
        bsp_min = 1.01
    if not math.isfinite(bsp_max):
        bsp_max = max(bsp_min, 100.0)
    bsp_min = max(1.01, round(bsp_min, 2))
    bsp_max = max(bsp_min, round(bsp_max, 2))
    # Garante bsp_low/bsp_high existem; sanitiza e sincroniza bsp_slider antes do widget
    if "bsp_low" not in st.session_state or "bsp_high" not in st.session_state:
        st.session_state["bsp_low"] = float(bsp_min)
        st.session_state["bsp_high"] = float(bsp_max)
    low = float(st.session_state["bsp_low"])
    high = float(st.session_state["bsp_high"])
    low = max(bsp_min, min(bsp_max, low))
    high = max(bsp_min, min(bsp_max, high))
    if low > high:
        high = low
    st.session_state["bsp_low"] = low
    st.session_state["bsp_high"] = high
    st.session_state["bsp_slider"] = (low, high)

    def _sync_bsp_from_slider() -> None:
        low, high = st.session_state["bsp_slider"]
        st.session_state["bsp_low"] = float(low)
        st.session_state["bsp_high"] = float(high)

    def _sync_bsp_low() -> None:
        low = max(bsp_min, min(bsp_max, float(st.session_state["bsp_low"])))
        high = float(st.session_state.get("bsp_high", bsp_max))
        if low > high:
            high = low
            st.session_state["bsp_high"] = high
        st.session_state["bsp_slider"] = (float(low), float(high))

    def _sync_bsp_high() -> None:
        high = max(bsp_min, min(bsp_max, float(st.session_state["bsp_high"])))
        low = float(st.session_state.get("bsp_low", bsp_min))
        if high < low:
            low = high
            st.session_state["bsp_low"] = low
        st.session_state["bsp_slider"] = (float(low), float(high))

    st.slider(
        "Faixa BSP alvo",
        min_value=float(bsp_min),
        max_value=float(bsp_max),
        step=0.01,
        key="bsp_slider",
        on_change=_sync_bsp_from_slider,
        disabled=is_consolidated,
    )
    c41, c42, _ = st.columns([1, 1, 2])
    with c41:
        st.number_input(
            "BSP minimo",
            min_value=float(bsp_min),
            max_value=float(bsp_max),
            step=0.01,
            format="%.2f",
            key="bsp_low",
            on_change=_sync_bsp_low,
            label_visibility="collapsed",
            disabled=is_consolidated,
        )
        st.caption("BSP min.")
    with c42:
        st.number_input(
            "BSP maximo",
            min_value=float(bsp_min),
            max_value=float(bsp_max),
            step=0.01,
            format="%.2f",
            key="bsp_high",
            on_change=_sync_bsp_high,
            label_visibility="collapsed",
            disabled=is_consolidated,
        )
        st.caption("BSP max.")

    # Volume total negociado mínimo
    volume_key = "min_total_volume"
    if volume_key not in st.session_state:
        st.session_state[volume_key] = 2000.0
    vcol, _ = st.columns([3, 7])
    with vcol:
        st.number_input(
            "Volume total negociado mínimo",
            min_value=0.0,
            max_value=1_000_000.0,
            step=100.0,
            format="%.0f",
            key=volume_key,
            help="Considera apenas corridas cuja soma de pptradedvol atinge o mínimo desejado.",
            disabled=is_consolidated,
        )
    return bsp_min, bsp_max, volume_key


def select_rows_for_view(df_filtered, is_consolidated):
    """Linhas de partida: as das consolidadas (modo consolidado) ou os sinais filtrados por data."""
    if is_consolidated and st.session_state.get("consolidated_strategies"):
        consolidated_strategies = st.session_state["consolidated_strategies"]
        _cached = st.session_state.get("consolidated_union_result")
        if _cached is not None and len(_cached) == 4:
            df_union, total_before, total_after, overlap = _cached
        else:
            df_union, total_before, total_after, overlap = _build_consolidated_df_by_groups(consolidated_strategies)
            st.session_state["consolidated_union_result"] = (df_union, total_before, total_after, overlap)
        viz_mode = st.session_state.get("visualize_mode", "Consolidado (Tudo)")
        if viz_mode == "Consolidado (So BACK)":
            if not df_union.empty and "entry_type" in df_union.columns:
                filt = df_union[df_union["entry_type"] == "back"].copy()
            else:
                filt = df_union.copy()
        elif viz_mode == "Consolidado (So LAY)":
            if not df_union.empty and "entry_type" in df_union.columns:
                filt = df_union[df_union["entry_type"] == "lay"].copy()
            else:
                filt = df_union.copy()
        elif isinstance(viz_mode, str) and viz_mode.startswith("Estrategia:"):
            chosen = next((s for s in consolidated_strategies if _visualize_label(s) == viz_mode), None)
            if chosen is not None:
                try:
                    region_g, source_g, market_g, rule_g = get_group_key(chosen)
                    signals_mtime_g = _get_signals_mtime(region_g, source_g, market_g, rule_g)
                    df_group = load_signals_enriched(region=region_g, source=source_g, market=market_g, rule=rule_g, signals_mtime=signals_mtime_g)
                    mask_i = _build_mask_from_strategy(df_group, chosen)
                    df_i = df_group[mask_i].copy()
                    df_i["dedup_key"] = _make_dedup_key(df_i)
                    df_i = df_i.drop_duplicates(subset=["dedup_key"])
                    filt = df_i
                except FileNotFoundError:
                    filt = df_union.copy()
            else:
                filt = df_union.copy()
        else:
            filt = df_union.copy()
        st.caption(f"Sinais: {total_before} | Unicos: {total_after} | Sobreposicao: {overlap}")
    else:
        filt = df_filtered.copy()
    return filt


def apply_volume_trap_filters(filt, volume_key, is_consolidated):
    """Aplica o volume mínimo e os traps escolhidos."""
    min_total_volume = float(st.session_state.get(volume_key, 2000.0))
    volume_series = pd.to_numeric(filt.get("total_matched_volume", pd.Series(dtype=float)), errors="coerce")
    if not is_consolidated:
        filt = filt[volume_series.fillna(0.0) >= min_total_volume]

    sel_traps = st.session_state.get("trap_ms", None)
    if not is_consolidated and sel_traps is not None:
        if sel_traps:
            trap_series_filt = pd.to_numeric(filt.get("trap_number", pd.Series(dtype=float)), errors="coerce")
            trap_series_filt = trap_series_filt.astype("Int64")
            filt = filt[trap_series_filt.isin(sel_traps)]
        else:
            filt = filt.iloc[0:0]
    return filt


def add_categories(filt):
    """Garante as colunas de categoria e devolve as letras de categoria presentes."""
    if ("category" in filt.columns) and ("category_token" in filt.columns):
        if not filt.empty:
            cat_letters = sorted(
                [c for c in filt["category"].dropna().unique().tolist() if isinstance(c, str) and c]
            )
        else:
            cat_letters = []
    else:
        cat_index = _build_category_index()
        if not filt.empty:
            filt["_key_track"] = filt["track_name"].astype(str).map(normalize_track_name)
            filt["_key_race"] = filt["race_time_iso"].astype(str)
            filt["category"] = filt.apply(
                lambda r: (cat_index.get((str(r["_key_track"]), str(r["_key_race"])), {}) or {}).get("letter", ""),
                axis=1,
            )
            filt["category_token"] = filt.apply(
                lambda r: (cat_index.get((str(r["_key_track"]), str(r["_key_race"])), {}) or {}).get("token", ""),
                axis=1,
            )
            cat_letters = sorted(
                [c for c in filt["category"].dropna().unique().tolist() if isinstance(c, str) and c]
            )
        else:
            cat_letters = []
    return cat_letters


def render_weekday_hour_filters(df_filtered, is_consolidated):
    """Filtros de dia da semana e de faixa de horário."""
    if not df_filtered.empty and "race_time_iso" in df_filtered.columns:
        st.caption("Dias da semana")
        tmp_ts = pd.to_datetime(df_filtered["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
        wd_series = tmp_ts.dt.weekday.dropna().astype(int)
        wd_unique = sorted(wd_series.unique().tolist())
        wd_names = {0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sab", 6: "Dom"}
        weekday_options = [wd_names[w] for w in wd_unique if w in wd_names]
        if weekday_options:
            wb1, wb2, _ = st.columns([1, 1, 2])
            with wb1:
                st.button(
                    "Todos",
                    key="weekdays_all",
                    on_click=lambda: st.session_state.update({"weekdays_ms": list(weekday_options)}),
                    disabled=is_consolidated,
                )
            with wb2:
                st.button(
                    "Limpar",
                    key="weekdays_none",
                    on_click=lambda: st.session_state.update({"weekdays_ms": []}),
                    disabled=is_consolidated,
                )
            if "weekdays_ms" not in st.session_state:
                st.session_state["weekdays_ms"] = list(weekday_options)
            else:
                existing_wd = st.session_state["weekdays_ms"]
                sanitized_wd = [w for w in existing_wd if w in weekday_options]
                if not sanitized_wd and existing_wd:
                    sanitized_wd = list(weekday_options)
                st.session_state["weekdays_ms"] = sanitized_wd
            st.multiselect(
                "Dias da semana",
                weekday_options,
                key="weekdays_ms",
                label_visibility="collapsed",
                disabled=is_consolidated,
            )
            sel_weekdays_nums = [
                num for num, label in wd_names.items()
                if label in st.session_state.get("weekdays_ms", [])
            ]
            st.session_state["sel_weekdays"] = sel_weekdays_nums

    if not df_filtered.empty and "race_time_iso" in df_filtered.columns:
        st.caption("Faixa de horário")
        hour_bucket = _compute_hour_bucket(df_filtered["race_time_iso"])
        bucket_order = ["00:00-03:59", "04:00-07:59", "08:00-12:00", "12:01-16:00", "16:01-20:00", "20:01-23:59"]
        bucket_options = [b for b in bucket_order if b in hour_bucket.dropna().unique().tolist()]
        if bucket_options:
            hb1, hb2, _ = st.columns([1, 1, 2])
            with hb1:
                st.button(
                    "Todos",
                    key="hour_buckets_all",
                    on_click=lambda: st.session_state.update({"hour_bucket_ms": list(bucket_options)}),
                    disabled=is_consolidated,
                )
            with hb2:
                st.button(
                    "Limpar",
                    key="hour_buckets_none",
                    on_click=lambda: st.session_state.update({"hour_bucket_ms": []}),
                    disabled=is_consolidated,
                )
            if "hour_bucket_ms" not in st.session_state:
                st.session_state["hour_bucket_ms"] = list(bucket_options)
            else:
                existing_hb = st.session_state["hour_bucket_ms"]
                sanitized_hb = [h for h in existing_hb if h in bucket_options]
                if not sanitized_hb and existing_hb:
                    sanitized_hb = list(bucket_options)
                st.session_state["hour_bucket_ms"] = sanitized_hb
            st.multiselect(
                "Faixa de horário",
                bucket_options,
                key="hour_bucket_ms",
                label_visibility="collapsed",
                disabled=is_consolidated,
            )


def render_category_filters(filt, cat_letters, sub_tokens, is_consolidated):
    """Filtros de categoria e de subcategoria."""
    st.caption("Categorias")
    if cat_letters:
        btn_all, btn_clear, _ = st.columns([1, 1, 6])
        with btn_all:
            st.button(
                "Todos",
                key="cats_all",
                on_click=lambda: st.session_state.update({"cats_ms": cat_letters}),
                disabled=is_consolidated,
            )
        with btn_clear:
            st.button(
                "Limpar",
                key="cats_none",
                on_click=lambda: st.session_state.update({"cats_ms": []}),
                disabled=is_consolidated,
            )
        if "cats_ms" not in st.session_state:
            st.session_state["cats_ms"] = list(cat_letters)
        else:
            existing_cats = st.session_state["cats_ms"]
            sanitized_cats = [c for c in existing_cats if c in cat_letters]
            if not sanitized_cats and existing_cats:
                sanitized_cats = list(cat_letters)
            st.session_state["cats_ms"] = sanitized_cats
        sel_cats = st.multiselect(
            "Categoria (A/B/D...)",
            cat_letters,
            key="cats_ms",
            label_visibility="collapsed",
            disabled=is_consolidated,
        )
        sel_cats = [c for c in sel_cats if c in cat_letters]
        st.session_state["sel_cats"] = sel_cats

    # Construção de sub_tokens filtrada por categorias selecionadas (DEPOIS que sel_cats foi atualizado)
    if "category_token" in filt.columns and not filt.empty:
        # Usa sel_cats atualizado (ou cats_ms como fallback)
        sel_cats_state = st.session_state.get("sel_cats")
        if not sel_cats_state:
            # fallback para cats_ms, se existir
            sel_cats_state = st.session_state.get("cats_ms")

        token_source = filt

        # Se houver categorias selecionadas e a coluna existir, restringe por elas
        if sel_cats_state and "category" in token_source.columns:
            token_source = token_source[token_source["category"].isin(sel_cats_state)]

        raw_tokens = [t for t in token_source["category_token"].dropna().astype(str).unique().tolist() if isinstance(t, str) and t]

        def _sub_sort_key(tok: str) -> tuple:
            m = re.match(r"^([A-Z]+)(\d+)$", str(tok))
            if m:
                return (m.group(1), int(m.group(2)))
            m2 = re.match(r"^([A-Z]+)", str(tok))
            return ((m2.group(1) if m2 else str(tok)), 0)

        sub_tokens = sorted(raw_tokens, key=_sub_sort_key)

    st.caption("Subcategorias")
    if sub_tokens:
        sb1, sb2 = st.columns([1, 1])
        with sb1:
            st.button(
                "Todos",
                key="subcats_all",
                on_click=lambda: st.session_state.update({"subcats_ms": sub_tokens}),
                disabled=is_consolidated,
            )
        with sb2:
            st.button(
                "Limpar",
                key="subcats_none",
                on_click=lambda: st.session_state.update({"subcats_ms": []}),
                disabled=is_consolidated,
            )
        if "subcats_ms" not in st.session_state:
            st.session_state["subcats_ms"] = list(sub_tokens)
        else:
            existing_sc = st.session_state["subcats_ms"]
            sanitized_sc = [t for t in existing_sc if t in sub_tokens]
            if not sanitized_sc and existing_sc:
                sanitized_sc = list(sub_tokens)
            st.session_state["subcats_ms"] = sanitized_sc
        sel_subcats = st.multiselect(
            "Subcategorias (A1/A2/D1/OR3/...)",
            sub_tokens,
            key="subcats_ms",
            label_visibility="collapsed",
            disabled=is_consolidated,
        )
        sel_subcats = [t for t in sel_subcats if t in sub_tokens]
        st.session_state["sel_subcats"] = sel_subcats
    return sub_tokens


def render_runner_trap_filters(filt, df_filtered, is_consolidated):
    """Aplica dia da semana e horário; filtros de número de corredores e de trap."""
    sel_weekdays_nums = st.session_state.get("sel_weekdays", None)
    if not is_consolidated and sel_weekdays_nums is not None:
        if sel_weekdays_nums:
            if "race_time_iso" in filt.columns and not filt.empty:
                ts_filt = pd.to_datetime(filt["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
                wd_filt = ts_filt.dt.weekday
                filt = filt[wd_filt.isin(sel_weekdays_nums)]
        else:
            filt = filt.iloc[0:0]

    sel_hour_buckets = st.session_state.get("hour_bucket_ms", None)
    if not is_consolidated and sel_hour_buckets is not None:
        if sel_hour_buckets:
            if "race_time_iso" in filt.columns and not filt.empty:
                hb_filt = _compute_hour_bucket(filt["race_time_iso"])
                filt = filt[hb_filt.isin(sel_hour_buckets)]
        else:
            filt = filt.iloc[0:0]

    st.caption("Numero de corredores")
    nr_vals = sorted([int(v) for v in pd.to_numeric(filt.get("num_runners", pd.Series(dtype=float)), errors="coerce").dropna().unique().tolist()])
    if nr_vals:
        btn_all, btn_clear, _ = st.columns([1, 1, 6])
        with btn_all:
            st.button(
                "Todos",
                key="nr_all",
                on_click=lambda: st.session_state.update({"num_runners_ms": nr_vals}),
                disabled=is_consolidated,
            )
        with btn_clear:
            st.button(
                "Limpar",
                key="nr_none",
                on_click=lambda: st.session_state.update({"num_runners_ms": []}),
                disabled=is_consolidated,
            )
        if "num_runners_ms" not in st.session_state:
            st.session_state["num_runners_ms"] = list(nr_vals)
        else:
            existing_nr = st.session_state["num_runners_ms"]
            sanitized_nr = [v for v in existing_nr if v in nr_vals]
            if not sanitized_nr and existing_nr:
                sanitized_nr = list(nr_vals)
            st.session_state["num_runners_ms"] = sanitized_nr
        sel_nr = st.multiselect(
            "Numero de corredores",
            nr_vals,
            key="num_runners_ms",
            label_visibility="collapsed",
            disabled=is_consolidated,
        )
        sel_nr = [int(v) for v in sel_nr if v in nr_vals]
        st.session_state["sel_num_runners"] = sel_nr
        if not is_consolidated:
            if sel_nr:
                filt = filt[filt["num_runners"].isin(sel_nr)]
            else:
                filt = filt.iloc[0:0]

    trap_series = pd.to_numeric(df_filtered.get("trap_number", pd.Series(dtype=float)), errors="coerce")
    trap_vals = sorted(trap_series.dropna().astype(int).unique().tolist())
    if trap_vals:
        st.caption("Trap")
        tb1, tb2, _ = st.columns([1, 1, 2])
        with tb1:
            st.button(
                "Todos",
                key="traps_all",
                on_click=lambda: st.session_state.update({"trap_ms": list(trap_vals)}),
                disabled=is_consolidated,
            )
        with tb2:
            st.button(
                "Limpar",
                key="traps_none",
                on_click=lambda: st.session_state.update({"trap_ms": []}),
                disabled=is_consolidated,
            )
        if "trap_ms" not in st.session_state:
            st.session_state["trap_ms"] = list(trap_vals)
        else:
            existing_traps = st.session_state["trap_ms"]
            sanitized_traps = [t for t in existing_traps if t in trap_vals]
            if not sanitized_traps and existing_traps:
                sanitized_traps = list(trap_vals)
            st.session_state["trap_ms"] = sanitized_traps
        st.multiselect("Traps", trap_vals, key="trap_ms", disabled=is_consolidated)
    return filt


def render_leader_filter(filt, is_consolidated):
    """Filtro de participação do líder (regra líder volume total)."""
    col_l1, col_l2 = st.columns([1, 2])
    with col_l1:
        leader_min = st.number_input(
            "Participacao do lider (%) min.",
            min_value=0.0,
            max_value=100.0,
            value=50.0,
            step=1.0,
            format="%.0f",
            disabled=is_consolidated,
        )
    if not is_consolidated:
        filt = filt[filt["leader_volume_share_pct"].fillna(0) >= float(leader_min)]
    return filt


def render_forecast_filters(filt, is_consolidated):
    """Filtros da regra Forecast Odds: rank e value ratio."""
    if "forecast_rank" in filt.columns:
        filt["forecast_rank"] = pd.to_numeric(filt["forecast_rank"], errors="coerce")
    if "value_ratio" in filt.columns:
        filt["value_ratio"] = pd.to_numeric(filt["value_ratio"], errors="coerce")
    st.caption("Filtros Forecast Odds")
    if "forecast_rank" in filt.columns and not filt.empty:
        rank_vals = sorted(pd.to_numeric(filt["forecast_rank"], errors="coerce").dropna().unique().astype(int).tolist())
        if not rank_vals:
            rank_vals = list(range(1, 7))
        if "forecast_rank_ms" not in st.session_state:
            st.session_state["forecast_rank_ms"] = list(rank_vals)
        else:
            existing_ranks = st.session_state["forecast_rank_ms"]
            if not isinstance(existing_ranks, list):
                existing_ranks = rank_vals
            sanitized_ranks = [r for r in existing_ranks if r in rank_vals]
            if not sanitized_ranks and existing_ranks:
                sanitized_ranks = list(rank_vals)
            st.session_state["forecast_rank_ms"] = sanitized_ranks
        col_rank, _ = st.columns([2, 8])
        with col_rank:
            sel_ranks = st.multiselect(
                "Forecast rank",
                options=rank_vals,
                key="forecast_rank_ms",
                disabled=is_consolidated,
            )
        if not is_consolidated and sel_ranks:
            filt = filt[filt["forecast_rank"].isin(sel_ranks)]
    if "value_ratio" in filt.columns and not filt.empty:
        vr = pd.to_numeric(filt["value_ratio"], errors="coerce").fillna(float("nan"))
        vmin = float(vr.min()) if vr.notna().any() else 0.0
        vmax = float(vr.max()) if vr.notna().any() else 1.0
        if vmin >= vmax:
            vmin, vmax = 0.0, max(1.0, vmax)
        # Session state como unica fonte; clamp ao intervalo atual
        if "value_ratio_min" not in st.session_state:
            st.session_state["value_ratio_min"] = float(vmin)
        if "value_ratio_max" not in st.session_state:
            st.session_state["value_ratio_max"] = float(vmax)
        vr_low = max(vmin, min(vmax, float(st.session_state["value_ratio_min"])))
        vr_high = max(vmin, min(vmax, float(st.session_state["value_ratio_max"])))
        if vr_low > vr_high:
            vr_high = vr_low
        st.session_state["value_ratio_min"] = vr_low
        st.session_state["value_ratio_max"] = vr_high
        if "only_value_bets" not in st.session_state:
            st.session_state["only_value_bets"] = False
        col_vr_wrapper, _ = st.columns([2, 8])
        with col_vr_wrapper:
            col_vr1, col_vr2 = st.columns(2)
            with col_vr1:
                value_ratio_min = st.number_input(
                    "Value ratio min",
                    min_value=vmin,
                    max_value=vmax,
                    step=0.05,
                    key="value_ratio_min",
                    disabled=is_consolidated,
                )
            with col_vr2:
                value_ratio_max = st.number_input(
                    "Value ratio max",
                    min_value=vmin,
                    max_value=vmax,
                    step=0.05,
                    key="value_ratio_max",
                    disabled=is_consolidated,
                )
        if not is_consolidated:
            filt = filt[filt["value_ratio"].fillna(float("nan")).between(value_ratio_min, value_ratio_max)]
        only_value_bets = st.checkbox(
            "Somente value bets (value_ratio >= 1.0)",
            key="only_value_bets",
            disabled=is_consolidated,
        )
        if not is_consolidated and only_value_bets:
            filt = filt[filt["value_ratio"].fillna(0.0) >= 1.0]
    return filt


def apply_selection_filters(
    filt, rule, entry_type, sel_tracks, bsp_min, bsp_max, cat_letters, sub_tokens, is_consolidated,
):
    """Aplica os filtros escolhidos nos widgets: pistas, regra, BSP, categorias e tipo de entrada."""
    if not is_consolidated and sel_tracks:
        filt = filt[filt["track_name"].isin(sel_tracks)]
    if not is_consolidated and rule == "terceiro_queda50":
        filt = filt[filt["pct_diff_second_vs_third"].fillna(0) > 50.0]
    if not is_consolidated:
        bsp_low = float(st.session_state.get("bsp_low", bsp_min))
        bsp_high = float(st.session_state.get("bsp_high", bsp_max))
        if entry_type == "both":
            filt = filt[
                ((filt["entry_type"] == "lay") & (filt["lay_target_bsp"].between(bsp_low, bsp_high))) |
                ((filt["entry_type"] == "back") & (filt["back_target_bsp"].between(bsp_low, bsp_high)))
            ]
        else:
            current_bsp_col = "lay_target_bsp" if entry_type == "lay" else "back_target_bsp"
            filt = filt[(filt[current_bsp_col] >= bsp_low) & (filt[current_bsp_col] <= bsp_high)]

    if not is_consolidated and cat_letters:
        sel_cats = st.session_state.get("sel_cats", [])
        if sel_cats:
            filt = filt[filt["category"].isin(sel_cats)]
        else:
            filt = filt.iloc[0:0]

    if not is_consolidated and sub_tokens:
        sel_subcats = st.session_state.get("sel_subcats", [])
        if sel_subcats:
            filt = filt[filt["category_token"].isin(sel_subcats)]
        else:
            filt = filt.iloc[0:0]

    if not is_consolidated and entry_type != "both":
        filt = filt[filt["entry_type"] == entry_type]
    return filt


def apply_stop_loss_filter(filt, entry_type, _stop_enabled, _stop_threshold):
    """Aplica o stop loss por dia (em 'ambos', separado para back e lay)."""
    if _stop_enabled and _stop_threshold > 0 and not filt.empty:
        if entry_type == "both":
            back_mask = filt["entry_type"] == "back"
            lay_mask = filt["entry_type"] == "lay"
            filt_back, stats_back = apply_daily_stop_loss(filt[back_mask].copy(), _stop_threshold)
            filt_lay, stats_lay = apply_daily_stop_loss(filt[lay_mask].copy(), _stop_threshold)
            filt = pd.concat([filt_back, filt_lay], ignore_index=True)
            filt = filt.sort_values("race_time_iso").reset_index(drop=True)
            st.session_state["_stop_loss_stats"] = {
                "dias_stopados": stats_back["dias_stopados"] + stats_lay["dias_stopados"],
                "dias_stopados_back": stats_back["dias_stopados"],
                "dias_stopados_lay": stats_lay["dias_stopados"],
            }
        else:
            filt, _stop_stats = apply_daily_stop_loss(filt, _stop_threshold)
            st.session_state["_stop_loss_stats"] = _stop_stats
    else:
        st.session_state["_stop_loss_stats"] = {"dias_stopados": 0, "dias_stopados_back": 0, "dias_stopados_lay": 0}
    return filt


def render_stop_loss_controls(entry_type, _stop_enabled):
    """Controles do stop loss por dia."""
    stop_col1, stop_col2, stop_col3 = st.columns([1, 1, 4])
    with stop_col1:
        st.checkbox(
            "Aplicar stop loss por dia",
            key="stop_loss_enabled",
            help="Quando ativo, apostas do dia sao zeradas apos o prejuizo acumulado do dia atingir o limiar.",
        )
    with stop_col2:
        st.number_input(
            "Limiar (unidades)",
            min_value=0.0,
            max_value=1000.0,
            step=1.0,
            format="%.0f",
            key="stop_loss_threshold",
            help="Parar apostas do dia quando prejuizo acumulado do dia atingir este valor (em unidades).",
            disabled=not _stop_enabled,
        )
    with stop_col3:
        if _stop_enabled:
            _n = st.session_state["_stop_loss_stats"].get("dias_stopados", 0)
            st.caption(f"Dias stopados: {_n}")
            if entry_type == "both":
                _nb = st.session_state["_stop_loss_stats"].get("dias_stopados_back", 0)
                _nl = st.session_state["_stop_loss_stats"].get("dias_stopados_lay", 0)
                st.caption("Em 'Ambos', o stop e aplicado separadamente a back e a lay (por dia). Back: %d | Lay: %d" % (_nb, _nl))
