"""Topo da tela: navegação, os cinco seletores e a carga dos sinais escolhidos."""

import pandas as pd
import streamlit as st

from src.horses.dashboard.labels import ENTRY_TYPE_LABELS, HORSE_RULE_LABELS_INV
from src.horses.dashboard.data import _get_signals_mtime, load_signals_enriched
from src.horses.dashboard.metrics import compute_export_pnl_roi
from src.horses.dashboard.filters import (
    _apply_filters_to_df_filtered,
    _build_mask_from_strategy,
    _get_dates_in_range_from_state,
)
from src.horses.dashboard.strategies import (
    _build_consolidated_df_by_groups,
    get_group_key,
    _make_dedup_key,
    _visualize_label,
)
from src.horses.dashboard.session import _reset_rule_dependent_state


def render_navigation():
    """Link para o dashboard de galgos e o CSS que limita a altura dos multiselects (com rolagem)."""
    col_nav, _ = st.columns([2, 10])
    col_nav.link_button("🐕 Ir para Galgos", "http://localhost:8501", use_container_width=True)

    # CSS global: limita altura dos multiselects (chips e lista) com rolagem
    st.markdown(
        """
        <style>
        /* Altura máx. do componente inteiro */
        div[data-testid="stMultiSelect"] {
            max-height: 200px;
            overflow-y: auto;
        }
        /* Altura máx. da área de chips selecionados */
        div[data-baseweb="tag-list"] {
            max-height: 90px;
            overflow-y: auto;
        }
        /* Altura máx. da lista suspensa de opções */
        div[data-baseweb="popover"] ul {
            max-height: 180px;
            overflow-y: auto;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_selectors(col_rule, rule_labels, col_prov, col_src, col_mkt, col_entry):
    """Seletores de regra, provedor, fonte de dados, mercado e tipo de entrada."""
    with col_rule:
        if "horse_rule_select_label" not in st.session_state:
            st.session_state["horse_rule_select_label"] = rule_labels[0]

        def _on_rule_change() -> None:
            _reset_rule_dependent_state()

        selected_rule_label = st.selectbox(
            "Regra",
            rule_labels,
            key="horse_rule_select_label",
            on_change=_on_rule_change,
        )
        rule = HORSE_RULE_LABELS_INV.get(selected_rule_label, "terceiro_queda50")

    with col_prov:
        prov_options = ["timeform", "sportinglife"]
        idx = 1 if st.session_state.get("provider") == "sportinglife" else 0
        provider = st.selectbox(
            "Provedor",
            prov_options,
            index=idx,
            key="provider",
        )

    with col_src:
        source_label_options = ["Top 3", "Forecast"]
        if rule == "forecast_odds":
            source = "forecast"
            source_label = "Forecast"
            st.caption("Forecast (fixo)")
        else:
            if "horse_source_select_label" not in st.session_state:
                st.session_state["horse_source_select_label"] = source_label_options[0]
            selected_source_label = st.selectbox(
                "Fonte de dados",
                source_label_options,
                key="horse_source_select_label",
            )
            source = "top3" if selected_source_label == "Top 3" else "forecast"
            source_label = selected_source_label

    with col_mkt:
        mkt_idx = 1 if st.session_state.get("market") == "place" else 0
        market = st.selectbox("Mercado", ["win", "place"], index=mkt_idx, key="market")

    with col_entry:
        entry_opt_labels = ["ambos", ENTRY_TYPE_LABELS["back"], ENTRY_TYPE_LABELS["lay"]]
        entry_type_from_state = st.session_state.get("entry_type", "both")
        entry_idx = {"both": 0, "back": 1, "lay": 2}.get(entry_type_from_state, 0)
        entry_label = st.selectbox("Tipo de entrada", entry_opt_labels, index=entry_idx)
        if entry_label == "ambos":
            entry_type = "both"
        else:
            entry_type = "back" if entry_label == ENTRY_TYPE_LABELS["back"] else "lay"
        st.session_state["entry_type"] = entry_type

    st.caption(f"Regra: {selected_rule_label} · Fonte: {source_label} · Mercado: {market} · Entrada: {entry_label} · Provedor: {provider}")
    return source, market, rule, entry_type, selected_rule_label, provider, source_label


def load_selected_signals(source, market, rule, entry_type, provider):
    """Carrega os sinais da seleção, aplica os filtros guardados e calcula o PnL e o ROI da exportação."""
    signals_mtime = _get_signals_mtime(source, market, rule, provider)
    df_early, enriched_prebuilt = load_signals_enriched(
        source=source,
        market=market,
        rule=rule,
        provider=provider,
        signals_mtime=signals_mtime,
    )
    if df_early.empty and not st.session_state.get("mf_loaded"):
        st.session_state["_df"] = pd.DataFrame()
        st.session_state["_df_filtered"] = pd.DataFrame()
        st.session_state["_filt"] = pd.DataFrame()
        st.session_state["_enriched_prebuilt"] = False
        export_pnl, export_roi = None, None
    else:
        if not df_early.empty and "is_green" in df_early.columns:
            df_early["is_green"] = df_early["is_green"].fillna(False).astype(bool)
        if not df_early.empty and "date" in df_early.columns:
            raw_date_values = df_early["date"].dropna().astype(str).unique().tolist()
            parsed_dates = []
            for date_str in raw_date_values:
                parsed = pd.to_datetime(date_str, errors="coerce")
                if pd.notna(parsed):
                    parsed_dates.append((date_str, parsed.date()))
            parsed_dates.sort(key=lambda item: item[1])
            if parsed_dates:
                min_date, max_date = parsed_dates[0][1], parsed_dates[-1][1]
                if "date_start_input" not in st.session_state:
                    st.session_state["date_start_input"] = min_date
                if "date_end_input" not in st.session_state:
                    st.session_state["date_end_input"] = max_date
        dates_in_range = _get_dates_in_range_from_state(df_early, st.session_state) if not df_early.empty else []
        df_filtered_early = df_early[df_early["date"].isin(dates_in_range)].copy() if dates_in_range else (df_early.iloc[0:0].copy() if not df_early.empty else pd.DataFrame())
        if "total_matched_volume" not in df_filtered_early.columns:
            df_filtered_early["total_matched_volume"] = pd.NA
        df_filtered_early["total_matched_volume"] = pd.to_numeric(df_filtered_early["total_matched_volume"], errors="coerce")

        is_consolidated = len(st.session_state.get("consolidated_strategies", [])) > 0
        if is_consolidated:
            st.session_state["applied_strategy"] = None

        if is_consolidated and st.session_state.get("consolidated_strategies"):
            consolidated_strategies = st.session_state["consolidated_strategies"]
            _cached = st.session_state.get("consolidated_union_result")
            if _cached is not None and len(_cached) == 4:
                df_union_early, _tb, _ta, _ov = _cached
            else:
                df_union_early, _tb, _ta, _ov = _build_consolidated_df_by_groups(consolidated_strategies)
                st.session_state["consolidated_union_result"] = (df_union_early, _tb, _ta, _ov)
            viz_mode = st.session_state.get("visualize_mode", "Consolidado (Tudo)")
            if viz_mode == "Consolidado (So BACK)" and not df_union_early.empty and "entry_type" in df_union_early.columns:
                filt_early = df_union_early[df_union_early["entry_type"] == "back"].copy()
            elif viz_mode == "Consolidado (So LAY)" and not df_union_early.empty and "entry_type" in df_union_early.columns:
                filt_early = df_union_early[df_union_early["entry_type"] == "lay"].copy()
            elif isinstance(viz_mode, str) and viz_mode.startswith("Estrategia:"):
                chosen = next((s for s in consolidated_strategies if _visualize_label(s) == viz_mode), None)
                if chosen is not None:
                    try:
                        source_g, market_g, rule_g, provider_g = get_group_key(chosen)
                        signals_mtime_g = _get_signals_mtime(source_g, market_g, rule_g, provider_g)
                        df_group, _ = load_signals_enriched(source=source_g, market=market_g, rule=rule_g, provider=provider_g, signals_mtime=signals_mtime_g)
                        mask_i = _build_mask_from_strategy(df_group, chosen)
                        df_i = df_group[mask_i].copy()
                        df_i["dedup_key"] = _make_dedup_key(df_i)
                        df_i = df_i.drop_duplicates(subset=["dedup_key"])
                        filt_early = df_i
                    except Exception:
                        filt_early = df_union_early.copy()
                else:
                    filt_early = df_union_early.copy()
            else:
                filt_early = df_union_early.copy()
            df_filtered_early = df_union_early
        else:
            filt_early = _apply_filters_to_df_filtered(df_filtered_early, st.session_state, rule, entry_type)

        st.session_state["_df"] = df_early
        st.session_state["_df_filtered"] = df_filtered_early
        st.session_state["_filt"] = filt_early
        st.session_state["_enriched_prebuilt"] = enriched_prebuilt
        base_amount_early = float(st.session_state.get("base_amount", 1.0))
        export_pnl, export_roi = compute_export_pnl_roi(filt_early, entry_type, base_amount_early)
        if is_consolidated:
            export_pnl, export_roi = None, None
    return export_pnl, export_roi
