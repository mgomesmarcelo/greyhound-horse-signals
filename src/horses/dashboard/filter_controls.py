"""Controles de filtro da tela, na ordem em que aparecem, e a aplicação deles aos sinais."""

import math
import datetime
import re

import pandas as pd
import streamlit as st

from src.horses.utils.text import normalize_track_name
from src.horses.dashboard.data import (
    _RACE_TIME_ISO_FORMAT,
    _build_category_index,
    _build_num_runners_index,
)
from src.horses.dashboard.filters import (
    DEBUG_DATES,
    NR_BUCKET_LABELS,
    _bucket_num_runners,
    _compute_hour_bucket_series,
)


def render_date_filters(df, is_consolidated):
    """Filtro de datas (calendário ou barra)."""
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

        cal_range_start = min(start_selected, end_selected)
        cal_range_end = max(start_selected, end_selected)

        slider_key = "date_range_slider"
        slider_min_dt = datetime.datetime.combine(min_date, datetime.time.min)
        slider_max_dt = datetime.datetime.combine(max_date, datetime.time.min)
        default_slider_value = (
            datetime.datetime.combine(sanitized_start, datetime.time.min),
            datetime.datetime.combine(sanitized_end, datetime.time.min),
        )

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

        bar_range_start = slider_start_date
        bar_range_end = slider_end_date

        if active_mode == "Barra":
            range_start, range_end = bar_range_start, bar_range_end
        else:
            range_start, range_end = cal_range_start, cal_range_end

        range_start = max(min_date, range_start)
        range_end = min(max_date, range_end)
        if range_start > range_end:
            range_end = range_start

        dates_in_range = [d for d, parsed in parsed_dates if range_start <= parsed <= range_end]

        if DEBUG_DATES:
            eff = st.session_state.get("_debug_dates_effective", {})
            ui_start = st.session_state.get("date_start_input", "")
            ui_end = st.session_state.get("date_end_input", "")
            ui_slider = st.session_state.get("date_range_slider", "")
            st.caption(
                f"[debug datas] Filtro early: date_mode={eff.get('date_mode', '?')} start={eff.get('start', '?')} end={eff.get('end', '?')} | "
                f"UI: date_start={ui_start} date_end={ui_end} date_mode={active_mode} slider={ui_slider}"
            )
    else:
        range_start = range_end = None
        dates_in_range = sorted(raw_date_values)

    df_filtered = df[df["date"].isin(dates_in_range)].copy() if dates_in_range else df.iloc[0:0].copy()
    return df_filtered


def render_track_filter(df_filtered):
    """Filtro de pistas, com os botões Todos e Limpar."""
    tracks = sorted(df_filtered["track_name"].dropna().unique().tolist())
    tb1, tb2, _ = st.columns([1, 1, 2])
    with tb1:
        st.button(
            "Todos",
            key="tracks_all",
            on_click=lambda: st.session_state.update({"tracks_ms": list(tracks)}),
        )
    with tb2:
        st.button(
            "Limpar",
            key="tracks_none",
            on_click=lambda: st.session_state.update({"tracks_ms": []}),
        )
    existing_tracks = st.session_state.get("tracks_ms")
    if existing_tracks is None:
        sanitized_tracks = list(tracks)
    else:
        sanitized_tracks = [t for t in existing_tracks if t in tracks]
        if not sanitized_tracks and existing_tracks:
            sanitized_tracks = list(tracks)
    st.session_state["tracks_ms"] = sanitized_tracks
    # Limita a altura da multiselect de pistas e adiciona rolagem
    st.markdown(
        """
            <style>
            /* Limita altura e rolagem apenas no multiselect de Pistas */
            #tracks-ms-container [data-testid="stMultiSelect"] > div {
                max-height: 260px;
                overflow-y: auto;
            }
            #tracks-ms-container [data-baseweb="tag-list"] {
                max-height: 220px;
                overflow-y: auto;
            }
            #tracks-ms-container [role="listbox"] {
                max-height: 220px;
                overflow-y: auto;
            }
            </style>
            """,
        unsafe_allow_html=True,
    )
    with st.container():
        st.markdown('<div id="tracks-ms-container">', unsafe_allow_html=True)
        st.multiselect("Pistas", tracks, default=sanitized_tracks, key="tracks_ms")
        st.markdown('</div>', unsafe_allow_html=True)


def render_bsp_volume_filters(df_filtered, rule, entry_type, is_consolidated):
    """Filtros de faixa de BSP e de volume mínimo negociado."""
    if entry_type == "lay":
        bsp_col = "lay_target_bsp"
        base_df_for_bsp = df_filtered[df_filtered["entry_type"] == "lay"]
    elif entry_type == "back":
        bsp_col = "back_target_bsp"
        base_df_for_bsp = df_filtered[df_filtered["entry_type"] == "back"]
    else:
        bsp_col = None
        base_df_for_bsp = df_filtered
    if entry_type == "both":
        if base_df_for_bsp.empty:
            bsp_min = 1.01
            bsp_max = 100.0
        else:
            combined_bsp = base_df_for_bsp[["lay_target_bsp", "back_target_bsp"]]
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

    if "bsp_low" not in st.session_state or "bsp_high" not in st.session_state:
        st.session_state["bsp_low"] = float(bsp_min)
        st.session_state["bsp_high"] = float(bsp_max)
    else:
        st.session_state["bsp_low"] = max(bsp_min, min(bsp_max, float(st.session_state["bsp_low"])))
        st.session_state["bsp_high"] = max(bsp_min, min(bsp_max, float(st.session_state["bsp_high"])))
        if st.session_state["bsp_low"] > st.session_state["bsp_high"]:
            st.session_state["bsp_high"] = st.session_state["bsp_low"]

    if "bsp_slider" not in st.session_state:
        st.session_state["bsp_slider"] = (float(st.session_state["bsp_low"]), float(st.session_state["bsp_high"]))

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
        value=(float(st.session_state["bsp_low"]), float(st.session_state["bsp_high"])),
        step=0.01,
        key="bsp_slider",
        on_change=_sync_bsp_from_slider,
    )
    c41, c42, _ = st.columns([1, 1, 2])
    with c41:
        st.number_input(
            "BSP minimo",
            min_value=float(bsp_min),
            max_value=float(bsp_max),
            value=float(st.session_state["bsp_low"]),
            step=0.01,
            format="%.2f",
            key="bsp_low",
            on_change=_sync_bsp_low,
            label_visibility="collapsed",
        )
        st.caption("BSP min.")
    with c42:
        st.number_input(
            "BSP maximo",
            min_value=float(bsp_min),
            max_value=float(bsp_max),
            value=float(st.session_state["bsp_high"]),
            step=0.01,
            format="%.2f",
            key="bsp_high",
            on_change=_sync_bsp_high,
            label_visibility="collapsed",
        )
        st.caption("BSP max.")

    # Volume total negociado mínimo: default = menor valor disponivel nos dados (como nos galgos: valor inicial que nao exclui nada)
    volume_key = "min_total_volume"
    if volume_key not in st.session_state:
        vol_series = df_filtered["total_matched_volume"].dropna()
        if len(vol_series):
            default_vol = max(0.0, float(vol_series.min()))
        else:
            default_vol = 0.0
        st.session_state[volume_key] = default_vol
    vcol, _ = st.columns([3, 7])
    with vcol:
        if rule != "forecast_odds":
            st.number_input(
                "Volume total negociado mínimo",
                min_value=0.0,
                step=100.0,
                format="%.0f",
                key=volume_key,
                help="Considera apenas corridas cuja soma de pptradedvol atinge o mínimo desejado.",
                disabled=is_consolidated,
            )
        else:
            st.number_input(
                "Volume total negociado mínimo",
                min_value=0.0,
                step=100.0,
                format="%.0f",
                key=volume_key,
                help="Forecast Odds nao usa filtro de volume; campo desabilitado.",
                disabled=True,
            )


def add_num_runners_fallback(df_filtered):
    """Preenche o número de corredores quando a coluna não veio nos sinais."""
    if "num_runners" not in df_filtered.columns:
        num_index = _build_num_runners_index()
        if not df_filtered.empty:
            df_filtered["_key_track"] = df_filtered["track_name"].astype(str).map(normalize_track_name)
            df_filtered["_key_race"] = df_filtered["race_time_iso"].astype(str)
            df_filtered["num_runners"] = df_filtered.apply(
                lambda r: num_index.get((str(r["_key_track"]), str(r["_key_race"])), pd.NA),
                axis=1,
            )


def apply_volume_filter(df_filtered, rule):
    """Aplica o volume mínimo negociado (não vale para a regra Forecast Odds)."""
    volume_key = "min_total_volume"
    if rule != "forecast_odds":
        min_total_volume = max(0.0, float(st.session_state.get(volume_key, 0.0)))
        volume_series_raw = pd.to_numeric(df_filtered.get("total_matched_volume", pd.Series(dtype=float)), errors="coerce")
        mask_volume = volume_series_raw.fillna(0.0)
        if not mask_volume.index.equals(df_filtered.index):
            mask_volume = mask_volume.reindex(df_filtered.index, fill_value=0.0)
        df_filtered = df_filtered[mask_volume >= min_total_volume]
    return df_filtered


def add_categories(df_filtered):
    """Faixa do número de corredores, categoria e subcategoria de cada corrida, e as opções dos filtros."""
    df_filtered = df_filtered.copy()
    df_filtered["num_runners_bucket"] = _bucket_num_runners(df_filtered.get("num_runners"))
    if ("category" not in df_filtered.columns) or ("category_token" not in df_filtered.columns):
        cat_index = _build_category_index()
        if not df_filtered.empty:
            df_filtered["_key_track"] = df_filtered["track_name"].astype(str).map(normalize_track_name)
            df_filtered["_key_race"] = df_filtered["race_time_iso"].astype(str)
            df_filtered["category"] = df_filtered.apply(
                lambda r: (cat_index.get((str(r["_key_track"]), str(r["_key_race"])), {}) or {}).get("letter", ""),
                axis=1,
            )
            df_filtered["category_token"] = df_filtered.apply(
                lambda r: (cat_index.get((str(r["_key_track"]), str(r["_key_race"])), {}) or {}).get("token", ""),
                axis=1,
            )
    cat_letters = sorted([c for c in df_filtered["category"].dropna().unique().tolist() if isinstance(c, str) and c]) if "category" in df_filtered.columns and not df_filtered.empty else []
    sel_cats_for_sub = st.session_state.get("cats_ms") or (cat_letters if cat_letters else [])
    token_source = df_filtered[df_filtered["category"].isin(sel_cats_for_sub)] if sel_cats_for_sub and "category" in df_filtered.columns else df_filtered
    raw_tokens = [t for t in token_source["category_token"].dropna().astype(str).unique().tolist() if isinstance(t, str) and t] if "category_token" in df_filtered.columns else []

    def _sub_sort_key(tok: str) -> tuple:
        m = re.match(r"^([A-Z]+)(\d+)$", str(tok))
        if m:
            return (m.group(1), int(m.group(2)))
        m2 = re.match(r"^([A-Z]+)", str(tok))
        return ((m2.group(1) if m2 else str(tok)), 0)

    sub_tokens = sorted(raw_tokens, key=_sub_sort_key) if raw_tokens else []
    return df_filtered, cat_letters, sub_tokens


def render_weekday_hour_filters(df_filtered, wd_names, is_consolidated):
    """Filtros de dia da semana e faixa de horário."""
    st.caption("Dias da semana")
    if not df_filtered.empty and "race_time_iso" in df_filtered.columns:
        df_filtered["hour_bucket"] = _compute_hour_bucket_series(df_filtered["race_time_iso"])
        bucket_order = ["08:00-12:00", "12:01-16:00", "16:01-20:00", "20:01-23:59"]
        bucket_options = [b for b in bucket_order if b in df_filtered["hour_bucket"].dropna().unique().tolist()]
        tmp_ts = pd.to_datetime(df_filtered["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
        wd_series = tmp_ts.dt.weekday.dropna().astype(int)
        wd_unique = sorted(wd_series.unique().tolist())
        weekday_options = [wd_names[w] for w in wd_unique if w in wd_names]
        if weekday_options:
            wb1, wb2, _ = st.columns([1, 1, 2])
            with wb1:
                st.button("Todos", key="weekdays_all", on_click=lambda: st.session_state.update({"weekdays_ms": list(weekday_options)}), disabled=is_consolidated)
            with wb2:
                st.button("Limpar", key="weekdays_none", on_click=lambda: st.session_state.update({"weekdays_ms": []}), disabled=is_consolidated)
            if "weekdays_ms" not in st.session_state:
                st.session_state["weekdays_ms"] = list(weekday_options)
            else:
                existing_wd = st.session_state["weekdays_ms"]
                sanitized_wd = [w for w in existing_wd if w in weekday_options]
                if not sanitized_wd and existing_wd:
                    sanitized_wd = list(weekday_options)
                st.session_state["weekdays_ms"] = sanitized_wd
            st.multiselect("Dias da semana", weekday_options, key="weekdays_ms", label_visibility="collapsed", disabled=is_consolidated)
        else:
            st.session_state["weekdays_ms"] = []
        st.caption("Faixa de horário")
        if bucket_options:
            hb1, hb2, _ = st.columns([1, 1, 2])
            with hb1:
                st.button("Todos", key="hour_buckets_all", on_click=lambda: st.session_state.update({"hour_bucket_ms": list(bucket_options)}), disabled=is_consolidated)
            with hb2:
                st.button("Limpar", key="hour_buckets_none", on_click=lambda: st.session_state.update({"hour_bucket_ms": []}), disabled=is_consolidated)
            if "hour_bucket_ms" not in st.session_state:
                st.session_state["hour_bucket_ms"] = list(bucket_options)
            else:
                existing_hb = st.session_state["hour_bucket_ms"]
                sanitized_hb = [h for h in existing_hb if h in bucket_options]
                if not sanitized_hb and existing_hb:
                    sanitized_hb = list(bucket_options)
                st.session_state["hour_bucket_ms"] = sanitized_hb
            st.multiselect("Faixa de horário", bucket_options, key="hour_bucket_ms", label_visibility="collapsed", disabled=is_consolidated)
        else:
            st.session_state["hour_bucket_ms"] = []
    else:
        st.caption("Faixa de horário")


def render_category_filters(cat_letters, sub_tokens, is_consolidated):
    """Filtros de categoria e subcategoria."""
    st.caption("Categorias")
    if cat_letters:
        btn_all, btn_clear, _ = st.columns([1, 1, 6])
        with btn_all:
            st.button("Todas", key="cats_all", on_click=lambda: st.session_state.update({"cats_ms": cat_letters}), disabled=is_consolidated)
        with btn_clear:
            st.button("Limpar", key="cats_none", on_click=lambda: st.session_state.update({"cats_ms": []}), disabled=is_consolidated)
        if "cats_ms" not in st.session_state:
            st.session_state["cats_ms"] = list(cat_letters)
        else:
            existing_cats = st.session_state["cats_ms"]
            sanitized_cats = [c for c in existing_cats if c in cat_letters]
            if not sanitized_cats and existing_cats:
                sanitized_cats = list(cat_letters)
            st.session_state["cats_ms"] = sanitized_cats
        st.multiselect("Categoria (G/H/M/N/...)", cat_letters, key="cats_ms", label_visibility="collapsed", disabled=is_consolidated)
    st.caption("Subcategorias")
    if sub_tokens:
        sb1, sb2, _ = st.columns([1, 1, 2])
        with sb1:
            st.button("Todas", key="subcats_all", on_click=lambda: st.session_state.update({"subcats_ms": sub_tokens}), disabled=is_consolidated)
        with sb2:
            st.button("Limpar", key="subcats_none", on_click=lambda: st.session_state.update({"subcats_ms": []}), disabled=is_consolidated)
        if "subcats_ms" not in st.session_state:
            st.session_state["subcats_ms"] = list(sub_tokens)
        else:
            existing_sc = st.session_state["subcats_ms"]
            sanitized_sc = [t for t in existing_sc if t in sub_tokens]
            if not sanitized_sc and existing_sc:
                sanitized_sc = list(sub_tokens)
            st.session_state["subcats_ms"] = sanitized_sc
        st.multiselect("Subcategorias (G1/HCP_CHS/MDN/...)", sub_tokens, key="subcats_ms", label_visibility="collapsed", disabled=is_consolidated)
    else:
        st.session_state["subcats_ms"] = []


def render_runner_filters(df_filtered, is_consolidated):
    """Filtro de faixa do número de corredores."""
    st.caption("Numero de corredores")
    nr_buckets = [b for b in NR_BUCKET_LABELS if b in df_filtered["num_runners_bucket"].dropna().unique().tolist()]
    if nr_buckets:
        btn_all, btn_clear, _ = st.columns([1, 1, 6])
        with btn_all:
            st.button("Todos", key="nr_bucket_all", on_click=lambda: st.session_state.update({"num_runners_bucket_ms": nr_buckets}), disabled=is_consolidated)
        with btn_clear:
            st.button("Limpar", key="nr_bucket_none", on_click=lambda: st.session_state.update({"num_runners_bucket_ms": []}), disabled=is_consolidated)
        if "num_runners_bucket_ms" not in st.session_state:
            st.session_state["num_runners_bucket_ms"] = nr_buckets.copy()
        else:
            existing_nr = st.session_state["num_runners_bucket_ms"]
            sanitized_nr = [v for v in existing_nr if v in nr_buckets]
            if not sanitized_nr and existing_nr:
                sanitized_nr = nr_buckets.copy()
            st.session_state["num_runners_bucket_ms"] = sanitized_nr
        st.multiselect("Numero de corredores (faixas)", nr_buckets, key="num_runners_bucket_ms", label_visibility="collapsed", disabled=is_consolidated)
    sel_nr = [v for v in st.session_state.get("num_runners_bucket_ms", []) if v in nr_buckets] if nr_buckets else []
    st.session_state["sel_num_runners_bucket"] = sel_nr


def render_leader_filter(rule):
    """Participação mínima do líder (só na regra do líder)."""
    if rule == "lider_volume_total":
        col_l1, col_l2 = st.columns([1, 2])
        with col_l1:
            if "leader_min" not in st.session_state:
                st.session_state["leader_min"] = 50.0
            st.number_input(
                "Participacao do lider (%) min.",
                min_value=0.0,
                max_value=100.0,
                value=float(st.session_state["leader_min"]),
                step=1.0,
                format="%.0f",
                key="leader_min",
            )


def render_forecast_filters(df_filtered, rule):
    """Filtros da regra Forecast Odds: posição no forecast e value ratio."""
    if rule == "forecast_odds":
        if "forecast_rank" in df_filtered.columns:
            df_filtered = df_filtered.copy()
            df_filtered["forecast_rank"] = pd.to_numeric(df_filtered["forecast_rank"], errors="coerce")
        if "value_ratio" in df_filtered.columns:
            df_filtered = df_filtered.copy()
            df_filtered["value_ratio"] = pd.to_numeric(df_filtered["value_ratio"], errors="coerce")
        if not df_filtered.empty and "forecast_rank" in df_filtered.columns:
            raw_ranks = df_filtered["forecast_rank"].dropna().unique().tolist()
            rank_vals = sorted(set(int(x) for x in raw_ranks if pd.notna(x) and isinstance(x, (int, float))))
            if not rank_vals:
                rank_vals = sorted(set(int(x) for x in raw_ranks if str(x).replace(".", "").isdigit()))
        else:
            rank_vals = []
        if rank_vals:
            if "forecast_rank_ms" not in st.session_state:
                st.session_state["forecast_rank_ms"] = list(rank_vals)
            existing_ranks = st.session_state.get("forecast_rank_ms") or []
            sanitized_ranks = [r for r in existing_ranks if r in rank_vals]
            if not sanitized_ranks and existing_ranks:
                sanitized_ranks = list(rank_vals)
            st.session_state["forecast_rank_ms"] = sanitized_ranks
            st.caption("Forecast Odds: rank e value ratio")
            btn_all, btn_clear, _ = st.columns([1, 1, 6])
            with btn_all:
                st.button("Todas", key="forecast_rank_all", on_click=lambda: st.session_state.update({"forecast_rank_ms": list(rank_vals)}))
            with btn_clear:
                st.button("Limpar", key="forecast_rank_none", on_click=lambda: st.session_state.update({"forecast_rank_ms": []}))
            col_rank, _ = st.columns([2, 8])
            with col_rank:
                st.multiselect(
                    "Forecast rank",
                    rank_vals,
                    default=sanitized_ranks,
                    key="forecast_rank_ms",
                )
        vmin, vmax = 0.0, 3.0
        if "value_ratio" in df_filtered.columns and not df_filtered["value_ratio"].isna().all():
            vr_valid = df_filtered["value_ratio"].dropna()
            if not vr_valid.empty:
                vmin = float(vr_valid.min())
                vmax = float(vr_valid.max())
        if "value_ratio_min" not in st.session_state:
            st.session_state["value_ratio_min"] = vmin
        if "value_ratio_max" not in st.session_state:
            st.session_state["value_ratio_max"] = vmax
        vr_low = max(vmin, min(vmax, float(st.session_state.get("value_ratio_min", vmin))))
        vr_high = max(vmin, min(vmax, float(st.session_state.get("value_ratio_max", vmax))))
        if vr_low > vr_high:
            vr_high = vr_low
        st.session_state["value_ratio_min"] = vr_low
        st.session_state["value_ratio_max"] = vr_high
        col_vr, _ = st.columns([2, 8])
        with col_vr:
            st.number_input("Value ratio min", min_value=vmin, max_value=vmax, value=vr_low, step=0.05, key="value_ratio_min")
            st.number_input("Value ratio max", min_value=vmin, max_value=vmax, value=vr_high, step=0.05, key="value_ratio_max")
        if "only_value_bets" not in st.session_state:
            st.session_state["only_value_bets"] = False
        st.checkbox("Somente value bets (value_ratio >= 1.0)", key="only_value_bets")
