"""Topo da tela: navegação, escolha de região, fonte, mercado e regra, e carga dos sinais."""

import pandas as pd
import streamlit as st

from src.greyhounds.config import RULE_LABELS, RULE_LABELS_INV, ENTRY_TYPE_LABELS, SOURCE_LABELS, SOURCE_LABELS_INV
from src.core.units import get_ref_factor, to_bool_series
from src.greyhounds.dashboard.data import _get_signals_mtime, load_signals_enriched
from src.greyhounds.dashboard.metrics import compute_export_pnl_roi
from src.greyhounds.dashboard.filters import (
    _apply_filters_to_df_filtered,
    _build_mask_from_strategy,
    _get_dates_in_range_from_state,
)
from src.greyhounds.dashboard.strategies import (
    _build_consolidated_df_by_groups,
    get_group_key,
    _make_dedup_key,
    _visualize_label,
)
from src.greyhounds.dashboard.session import _reset_rule_dependent_state


# Fator de referência usado quando não há dados carregados.
DEFAULT_REF_FACTOR: float = 10.0


def render_navigation():
    """Barra do topo: link para o dashboard de cavalos e botão do monitor de entradas."""
    if "view_entradas" not in st.session_state:
        # Verifica se a URL tem ?view=sinais para abrir direto
        if "view" in st.query_params and st.query_params["view"] == "sinais":
            st.session_state["view_entradas"] = True
        else:
            st.session_state["view_entradas"] = False

    def _toggle_entradas():
        st.session_state["view_entradas"] = not st.session_state["view_entradas"]
        # Atualiza a URL para facilitar os favoritos
        if st.session_state["view_entradas"]:
            st.query_params["view"] = "sinais"
        else:
            st.query_params.clear()

    col_nav, col_monitor, col_gen, _ = st.columns([2, 3, 2, 5])
    col_nav.link_button("🐎 Ir para Cavalos", "http://localhost:8502", use_container_width=True)

    btn_label = "🔙 Voltar ao Laboratório" if st.session_state["view_entradas"] else "📝 Monitor de Entradas do Dia"
    col_monitor.button(btn_label, use_container_width=True, on_click=_toggle_entradas)
    return col_gen


def render_selectors():
    """Seletores de região, fonte de dados, regra, mercado e tipo de entrada."""
    col_reg, col_src, col_rule, col_mkt, col_entry, _ = st.columns([1, 1, 1, 1, 1, 1])

    with col_reg:
        if "region_select" not in st.session_state:
            st.session_state["region_select"] = "UK"

        def _on_region_change() -> None:
            _reset_rule_dependent_state()

        region = st.selectbox(
            "Região",
            ["UK", "AUS"],
            key="region_select",
            on_change=_on_region_change,
        )

    # Mapeamento dinâmico de restrições
    VALID_SOURCES_BY_REGION = {
        "UK": ["top3", "forecast", "betfair_resultado"],
        "AUS": ["iggy"]
    }
    VALID_RULES_BY_SOURCE = {
        "top3": ["lider_volume_total", "terceiro_queda50"],
        "forecast": ["forecast_odds"],
        "betfair_resultado": ["lider_volume_total", "terceiro_queda50"],
        "iggy": ["lider_volume_total", "terceiro_queda50", "forecast_odds"]
    }

    # Coluna 1: Fonte de Dados (invertida com Regra de Seleção para fluxo lógico)
    source_options = VALID_SOURCES_BY_REGION.get(region, ["top3"])
    source_label_options = [SOURCE_LABELS.get(opt, opt) for opt in source_options]

    with col_src:
        if "source_select_label" not in st.session_state or st.session_state["source_select_label"] not in source_label_options:
            st.session_state["source_select_label"] = source_label_options[0]

        def _on_source_change() -> None:
            _reset_rule_dependent_state()

        selected_source_label = st.selectbox(
            "Fonte de dados",
            source_label_options,
            key="source_select_label",
            on_change=_on_source_change,
        )
        source = SOURCE_LABELS_INV.get(selected_source_label, source_options[0])
    source_label = SOURCE_LABELS.get(source, source)

    # Coluna 2: Regra de Seleção (agora depende da Fonte de Dados)
    rule_options = VALID_RULES_BY_SOURCE.get(source, ["terceiro_queda50"])
    rule_label_options = [RULE_LABELS.get(opt, opt) for opt in rule_options]

    with col_rule:
        if "rule_select_label" not in st.session_state or st.session_state["rule_select_label"] not in rule_label_options:
            st.session_state["rule_select_label"] = rule_label_options[0]

        def _on_rule_change() -> None:
            _reset_rule_dependent_state()

        selected_rule_label = st.selectbox(
            "Regra de selecao",
            rule_label_options,
            key="rule_select_label",
            on_change=_on_rule_change,
        )
        rule = RULE_LABELS_INV.get(selected_rule_label, rule_options[0])


    with col_mkt:
        market = st.selectbox("Mercado", ["win", "place"], index=0)
    with col_entry:
        entry_opt_labels = ["ambos", ENTRY_TYPE_LABELS["back"], ENTRY_TYPE_LABELS["lay"]]
        entry_label = st.selectbox("Tipo de entrada", entry_opt_labels, index=0)
        if entry_label == "ambos":
            entry_type = "both"
        else:
            entry_type = "back" if entry_label == ENTRY_TYPE_LABELS["back"] else "lay"

    st.caption(f"Regra selecionada: {selected_rule_label} · Fonte de dados: {source_label}")
    return region, source, market, rule, entry_type, selected_source_label, selected_rule_label


def load_selected_signals(region, source, market, rule, entry_type, is_consolidated):
    """Carrega os sinais da seleção, aplica os filtros guardados e calcula o PnL e o ROI da exportação."""
    signals_mtime = _get_signals_mtime(region, source, market, rule)
    df_early = None
    try:
        df_early = load_signals_enriched(region=region, source=source, market=market, rule=rule, signals_mtime=signals_mtime)
    except FileNotFoundError:
        df_early = pd.DataFrame()
    ref_factor = DEFAULT_REF_FACTOR
    if df_early is None or df_early.empty:
        st.session_state["_df"] = pd.DataFrame()
        st.session_state["_df_filtered"] = pd.DataFrame()
        st.session_state["_filt"] = pd.DataFrame()
        export_pnl, export_roi = None, None
    else:
        if "is_green" in df_early.columns:
            df_early["is_green"] = to_bool_series(df_early["is_green"])
        elif "win_lose" in df_early.columns:
            win_numeric = pd.to_numeric(df_early["win_lose"], errors="coerce")
            entry_series = df_early.get("entry_type", pd.Series(dtype=str)).astype(str)
            df_early["is_green"] = False
            df_early.loc[entry_series == "back", "is_green"] = win_numeric.loc[entry_series == "back"] == 1
            df_early.loc[entry_series == "lay", "is_green"] = win_numeric.loc[entry_series == "lay"] == 0
        ref_factor = get_ref_factor(df_early)
        st.session_state["_df"] = df_early
        dates_in_range = _get_dates_in_range_from_state(df_early, st.session_state)
        df_filtered_early = df_early[df_early["date"].isin(dates_in_range)].copy() if dates_in_range else df_early.iloc[0:0].copy()
        if "total_matched_volume" not in df_filtered_early.columns:
            df_filtered_early["total_matched_volume"] = pd.NA
        df_filtered_early["total_matched_volume"] = pd.to_numeric(df_filtered_early["total_matched_volume"], errors="coerce")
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
                        region_g, source_g, market_g, rule_g = get_group_key(chosen)
                        signals_mtime_g = _get_signals_mtime(region_g, source_g, market_g, rule_g)
                        df_group = load_signals_enriched(region=region_g, source=source_g, market=market_g, rule=rule_g, signals_mtime=signals_mtime_g)
                        mask_i = _build_mask_from_strategy(df_group, chosen)
                        df_i = df_group[mask_i].copy()
                        df_i["dedup_key"] = _make_dedup_key(df_i)
                        df_i = df_i.drop_duplicates(subset=["dedup_key"])
                        filt_early = df_i
                    except FileNotFoundError:
                        filt_early = df_union_early.copy()
                else:
                    filt_early = df_union_early.copy()
            else:
                filt_early = df_union_early.copy()
            df_filtered_early = df_union_early
        else:
            filt_early = _apply_filters_to_df_filtered(df_filtered_early, st.session_state, rule, entry_type)
        st.session_state["_filt"] = filt_early
        st.session_state["_df_filtered"] = df_filtered_early
        base_amount_early = float(st.session_state.get("base_amount", 1.0))
        export_pnl, export_roi = compute_export_pnl_roi(filt_early, entry_type, base_amount_early, ref_factor=ref_factor)
        if is_consolidated:
            export_pnl, export_roi = None, None
    return ref_factor, export_pnl, export_roi
