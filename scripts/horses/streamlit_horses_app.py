import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.core.auth import require_login
from src.horses.dashboard.labels import HORSE_RULE_LABELS
from src.horses.dashboard.panels import _render_base_amount_input
from src.horses.dashboard.session import apply_pending_actions, init_session_state
from src.horses.dashboard.selection import (
    load_selected_signals,
    render_navigation,
    render_selectors,
)
from src.horses.dashboard.toolbar import (
    render_consolidated_import,
    render_debug_info,
    render_enrichment_check,
    render_export_buttons,
    render_pending_strategy_choice,
    render_robot_section,
    render_statement_import,
    render_statement_section,
    render_strategy_banner,
    render_strategy_import,
)
from src.horses.dashboard.filter_controls import (
    add_categories,
    add_num_runners_fallback,
    apply_volume_filter,
    render_bsp_volume_filters,
    render_category_filters,
    render_date_filters,
    render_forecast_filters,
    render_leader_filter,
    render_runner_filters,
    render_track_filter,
    render_weekday_hour_filters,
)
from src.horses.dashboard.results import render_breakdown_charts, render_result_blocks


# --- PASSO 1 (diff guiado): Blocos que existem em greyhounds e foram portados ou nao se aplicam a horses ---
# GREYHOUNDS tem / HORSES:
# - init/sanitize session_state (consolidated_strategies, MF, pending_import, etc.): horses nao tem modo consolidado/MF; portado apenas init de filtros (weekdays_ms, hour_bucket_ms) e CORE_STATE_KEYS.
# - CORE_STATE_KEYS, RULE_EXTRA_KEYS: portado para horses (sem trap_ms; horses usa num_runners_bucket_ms; RULE_EXTRA_KEYS com leader_min para lider_volume_total).
# - Indices cacheados (category_index, num_runners_index): horses ja tinha; greyhounds usa drop_duplicates e mask no category_index (portado otimizacao opcional no cached).
# - Filtros: date range (horses ja tinha), tracks (ja tinha), categories/subcategories (ja tinha), num_runners (ja tinha como bucket), BSP (ja tinha), min_total_volume (ja tinha), leader_min (ja tinha). FALTANDO: weekdays_ms, hour_bucket_ms -> portado.
# - Filtro trap: greyhounds tem trap_number; horses nao tem trap -> nao portado (omitido).
# - forecast_rank, value_ratio, only_value_bets: regra forecast_odds em greyhounds; horses nao tem essa regra -> nao portado.
# - Graficos/metricas: horses ja tem ROI/PnL, drawdown, por pista, mensal, evolucao; portado _compute_hour_bucket_series e filtro por hora para alinhar UX.
# - load_signals_enriched: horses ja tinha; portado enriquecimento vetorizado (keys_series.map) em vez de apply.
# - Provider: horses ja passa provider (timeform/sportinglife) em paths e selectbox.
#
# Export/Import estrategia (CSV): colunas exportadas (exemplo):
# strategy_name,created_at,rule_select_label,source_select_label,provider,market,entry_type,
# date_start_input,date_end_input,tracks_ms,cats_ms,subcats_ms,weekdays_ms,hour_bucket_ms,
# num_runners_bucket_ms,bsp_low,bsp_high,min_total_volume,leader_min,forecast_rank_ms,
# value_ratio_min,value_ratio_max,only_value_bets


def main() -> None:
    st.set_page_config(page_title="Sinais LAY/BACK - Cavalos", layout="wide")
    require_login()
    st.title("Sinais LAY/BACK - Estratégias Cavalos")
    render_navigation()

    # Seletores principais (regra, fonte, mercado, entrada, provedor)
    # Ordem pedida: Regra -> Provedor -> Fonte -> Mercado -> Entrada
    col_rule, col_prov, col_src, col_mkt, col_entry = st.columns([1.6, 1.0, 1.2, 1.0, 1.2])

    rule_label_pairs = [(k, v) for k, v in HORSE_RULE_LABELS.items()]
    rule_labels = [label for _, label in rule_label_pairs]

    init_session_state()

    apply_pending_actions()

    (
        source, market, rule, entry_type, selected_rule_label, provider, source_label,
    ) = render_selectors(
        col_rule, rule_labels, col_prov, col_src, col_mkt, col_entry,
    )

    export_pnl, export_roi = load_selected_signals(source, market, rule, entry_type, provider)

    import_feedback_msg = st.session_state.pop("import_feedback", None)
    is_consolidated = len(st.session_state.get("consolidated_strategies", [])) > 0

    col_restore, col_exp, col_imp, col_imp_cons, col_mf, col_clear = st.columns(6)
    with col_restore:
        if st.button("Restaurar filtros", key="restore_filters_btn", disabled=is_consolidated):
            st.session_state["pending_restore_filters"] = True
            st.rerun()
        if import_feedback_msg:
            st.caption(import_feedback_msg)
    with col_exp:
        snapshot, csv_bytes = render_export_buttons(
            market, entry_type, selected_rule_label, source_label, provider, export_pnl, export_roi,
            is_consolidated,
        )
    with col_imp:
        render_strategy_import(is_consolidated)
    with col_imp_cons:
        render_consolidated_import()
    with col_mf:
        render_statement_import()
    with col_clear:
        if st.button("Limpar consolidadas", key="clear_consolidated_btn"):
            st.session_state["pending_clear_consolidated"] = True
            st.rerun()

    render_robot_section(snapshot, csv_bytes, is_consolidated)

    render_pending_strategy_choice()

    render_strategy_banner(is_consolidated)

    df = st.session_state.get("_df", pd.DataFrame())
    render_debug_info(df, source, market, rule, provider)

    if df.empty and not st.session_state.get("mf_loaded"):
        st.info(
            "Nenhum sinal encontrado para a selecao. "
            "Gere antes com: python scripts/horses/generate_horse_signals.py --source {src} --market {mkt} --rule {rule} --entry_type {et}".format(
                src=source, mkt=market, rule=rule, et=entry_type
            )
        )
        return

    if st.session_state.get("mf_loaded"):
        render_statement_section()
        if df.empty:
            return

    # Check rapido enriched: categoria, race_ts, num_runners (remover apos validar port)
    render_enrichment_check(df)

    df_filtered = st.session_state.get("_df_filtered", pd.DataFrame()).copy()
    if not df_filtered.empty and entry_type != "both":
        df_filtered = df_filtered[df_filtered["entry_type"] == entry_type]
    if "total_matched_volume" not in df_filtered.columns:
        df_filtered["total_matched_volume"] = pd.NA
    df_filtered["total_matched_volume"] = pd.to_numeric(df_filtered["total_matched_volume"], errors="coerce")

    # Filtros principais: datas, pistas, BSP
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        df_filtered = render_date_filters(df, is_consolidated)

    with col_f2:
        render_track_filter(df_filtered)

    with col_f3:
        render_bsp_volume_filters(df_filtered, rule, entry_type, is_consolidated)

    # Enriquecimento: num_runners fallback se faltar
    add_num_runners_fallback(df_filtered)

    # Aplicar filtro de volume (widget esta em col_f3)
    df_filtered = apply_volume_filter(df_filtered, rule)

    # Bucket de num_runners e enriquecimento de categoria (para opcoes da linha 2)
    df_filtered, cat_letters, sub_tokens = add_categories(df_filtered)

    # Linha 2 de filtros (como no dashboard dos galgos): col_s1 | col_s2 | col_s3
    col_s1, col_s2, col_s3 = st.columns(3)
    wd_names = {0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sab", 6: "Dom"}
    with col_s1:
        render_weekday_hour_filters(df_filtered, wd_names, is_consolidated)

    with col_s2:
        render_category_filters(cat_letters, sub_tokens, is_consolidated)

    with col_s3:
        render_runner_filters(df_filtered, is_consolidated)

    # Regra líder (apenas widget; aplicacao em _apply_filters_to_df_filtered)
    render_leader_filter(rule)

    # Filtros especificos para regra forecast_odds (apenas widgets; aplicacao em _apply_filters_to_df_filtered)
    render_forecast_filters(df_filtered, rule)

    # Fonte unica de dados filtrados (Fase 2): _filt é construido no bloco early via _apply_filters_to_df_filtered
    filt = st.session_state.get("_filt", pd.DataFrame())

    # Eixo X
    x_axis_mode = st.radio(
        "Eixo X dos graficos de evolucao",
        ["Dia", "Bet"],
        index=0,
        horizontal=True,
        help="Altere entre datas ou sequencia de apostas",
    )

    # Campo base (único) pos-filtros
    _render_base_amount_input(default=1.0)

    filt = st.session_state.get("_filt", pd.DataFrame())
    render_result_blocks(filt, entry_type, x_axis_mode)

    render_breakdown_charts(filt, entry_type, x_axis_mode)


if __name__ == "__main__":
    main()
