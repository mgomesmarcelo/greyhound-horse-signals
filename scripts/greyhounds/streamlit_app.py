import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.core.auth import require_login
from src.greyhounds.dashboard.charts import (
    _render_bsp_range_perf,
    _render_forecast_rank_perf,
    _render_hour_bucket_perf,
    _render_trap_perf,
    _render_weekday_perf,
)
from src.greyhounds.dashboard.panels import _render_base_amount_input, _render_monthly_table
from src.greyhounds.dashboard.session import apply_pending_actions, init_session_state
from src.greyhounds.dashboard.selection import (
    load_selected_signals,
    render_navigation,
    render_selectors,
)
from src.greyhounds.dashboard.daily_view import render_daily_entries_view
from src.greyhounds.dashboard.toolbar import (
    render_consolidated_import,
    render_debug_info,
    render_export_buttons,
    render_robot_save,
    render_statement_import,
    render_statement_section,
    render_strategy_banner,
    render_strategy_import,
)
from src.greyhounds.dashboard.filter_controls import (
    add_categories,
    apply_selection_filters,
    apply_stop_loss_filter,
    apply_volume_trap_filters,
    render_bsp_volume_filters,
    render_category_filters,
    render_date_filters,
    render_forecast_filters,
    render_leader_filter,
    render_runner_trap_filters,
    render_stop_loss_controls,
    render_track_filter,
    render_weekday_hour_filters,
    select_rows_for_view,
)
from src.greyhounds.dashboard.results import (
    render_both_results,
    render_breakdown_charts,
    render_evolution_charts,
    render_pnl_dispersion,
    render_results_table,
    render_summary_metrics,
    render_value_ratio_dispersion,
)


def main() -> None:
    st.set_page_config(page_title="Greyhounds", layout="wide")
    require_login()

    # Inicializacao do modo consolidado e estrategias
    init_session_state()

    # Aplicar estrategia pendente ANTES de qualquer widget (evita StreamlitAPIException)
    apply_pending_actions()

    is_consolidated = len(st.session_state.get("consolidated_strategies", [])) > 0
    if is_consolidated:
        st.session_state["applied_strategy"] = None

    st.title("Sinais LAY/BACK - Estrategias Greyhounds")
    
    col_gen = render_navigation()
    
    if st.session_state["view_entradas"]:
        render_daily_entries_view(col_gen)

        st.stop()

    # (Sem CSS custom)  Restaurado layout padrao do Streamlit

    # seletores de regra, fonte, mercado e tipo de entrada
    (
        region, source, market, rule, entry_type, selected_source_label, selected_rule_label,
    ) = render_selectors()

    # Carregar dados e construir filt antes do header (para export com PNL/ROI do mesmo run)
    ref_factor, export_pnl, export_roi = load_selected_signals(
        region, source, market, rule, entry_type, is_consolidated,
    )

    import_feedback_msg = st.session_state.pop("import_feedback", None)

    col_restore, col_exp, col_imp, col_imp_cons, col_mf, col_clear = st.columns(6)
    with col_restore:
        if st.button("Restaurar filtros", key="restore_filters_btn", disabled=is_consolidated):
            st.session_state["pending_restore_filters"] = True
            st.rerun()
        if import_feedback_msg:
            st.caption(import_feedback_msg)
    with col_exp:
        snapshot, csv_bytes = render_export_buttons(
            market, entry_type, selected_source_label, selected_rule_label, export_pnl, export_roi,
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

    render_robot_save(snapshot, csv_bytes, is_consolidated)

    # UI condicional: consolidado, estrategia aplicada ou default
    render_strategy_banner(is_consolidated)

    df = st.session_state.get("_df", pd.DataFrame())
    render_debug_info(df, source, market, rule)
    if df.empty and not st.session_state.get("mf_loaded"):
        st.info("Nenhum sinal encontrado para a selecao. Gere antes com: python scripts/greyhounds/generate_greyhound_signals.py --source {src} --market {mkt} --rule {rule} --entry_type both".format(src=source, mkt=market, rule=rule))
        return

    # Secao Statement MarketFeeder (quando importado)
    if st.session_state.get("mf_loaded"):
        render_statement_section()
        if df.empty:
            return

    df_filtered = st.session_state["_df_filtered"]
    filt = st.session_state["_filt"]

    # Filtros (sem ratio; regra fixa >50%)
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        render_date_filters(df, is_consolidated)
    with col_f2:
        sel_tracks = render_track_filter(df_filtered, is_consolidated)
    with col_f3:
        bsp_min, bsp_max, volume_key = render_bsp_volume_filters(
            df_filtered, entry_type, is_consolidated,
        )

        # (campo movido para a frente do cabecalho de Stake)

    filt = select_rows_for_view(df_filtered, is_consolidated)

    filt = apply_volume_trap_filters(filt, volume_key, is_consolidated)

    # Enriquecimento: categoria por corrida (para UI de Categorias/Subcategorias na linha 2)
    cat_letters = add_categories(filt)
    # sub_tokens será calculado depois que sel_cats for atualizado
    sub_tokens = []

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        render_weekday_hour_filters(df_filtered, is_consolidated)
    with col_s2:
        sub_tokens = render_category_filters(filt, cat_letters, sub_tokens, is_consolidated)
    with col_s3:
        filt = render_runner_trap_filters(filt, df_filtered, is_consolidated)

    # Filtro adicional: participacao do lider (somente para regra lider_volume_total)
    if rule == "lider_volume_total":
        filt = render_leader_filter(filt, is_consolidated)

    # Filtros especificos para regra forecast_odds
    if rule == "forecast_odds":
        filt = render_forecast_filters(filt, is_consolidated)

    filt = apply_selection_filters(
        filt, rule, entry_type, sel_tracks, bsp_min, bsp_max, cat_letters, sub_tokens,
        is_consolidated,
    )

    # Stop loss: aplicar ANTES dos widgets. Em "Ambos", aplicar separadamente a back e a lay (por dia).
    _stop_enabled = st.session_state.get("stop_loss_enabled", False)
    _stop_threshold = float(st.session_state.get("stop_loss_threshold", 10.0))
    filt = apply_stop_loss_filter(filt, entry_type, _stop_enabled, _stop_threshold)
    st.session_state["_filt_display"] = filt
    filt = st.session_state["_filt_display"]
    _filt_display = filt

    # Stop loss por dia: UI (widgets atualizam session_state para a proxima execucao)
    render_stop_loss_controls(entry_type, _stop_enabled)

    # Seletor global do eixo X para graficos de evolucao
    x_axis_mode = st.radio(
        "Eixo X dos graficos de evolucao",
        ["Dia", "Bet"],
        index=0,
        horizontal=True,
        help="Altere entre datas ou sequencia de apostas",
    )

    # Campo base (único) pos-filtros, antes de renderizar resultados
    _render_base_amount_input()

    # Dispersao do value_ratio (forecast_odds ou consolidado com coluna value_ratio)
    if "value_ratio" in filt.columns and not filt.empty:
        render_value_ratio_dispersion(filt, _filt_display, entry_type)

    # Dispersao do retorno por aposta (pnl_stake_ref)
    _has_pnl_col = not filt.empty and ("pnl_stake_ref" in filt.columns or "pnl_stake_fixed_10" in filt.columns)
    if _has_pnl_col:
        render_pnl_dispersion(filt, _filt_display, entry_type)

    # Enriquecimento feito antes; agora renderizacao por bloco (usa _filt_display = filt com stop aplicado)
    if entry_type == "both":
        render_both_results(
            _filt_display, rule, x_axis_mode, _stop_enabled, _stop_threshold, ref_factor,
            _has_pnl_col, is_consolidated,
        )
    else:
        # Evita duplicacao quando selecionado apenas um tipo: usar apenas os paineis agregados abaixo
        pass

    # Quando apenas um tipo e selecionado, exibimos o agregado desse tipo.
    # Quando "both", os blocos BACK e LAY ja foram exibidos acima; evitamos repetir dados agregados.
    if entry_type != "both":
        scale_factor = render_summary_metrics(filt, entry_type, ref_factor, is_consolidated)

        # Graficos de evolucao (por dia ou por bet) com opcao de minimizar
        render_evolution_charts(
            filt, entry_type, scale_factor, x_axis_mode, _stop_enabled, _stop_threshold,
        )

        # Desempenho por dia da semana (antes da tabela)
        _render_weekday_perf(filt, entry_type, ref_factor=ref_factor)
        _render_trap_perf(filt, entry_type, ref_factor=ref_factor)
        _render_hour_bucket_perf(filt, entry_type, ref_factor=ref_factor)
        _render_forecast_rank_perf(filt, entry_type, ref_factor=ref_factor)
        _render_bsp_range_perf(filt, entry_type, ref_factor=ref_factor)

        # Relatorio mensal (entre desempenho semanal e tabela)
        _render_monthly_table(filt, entry_type, ref_factor=ref_factor)

        # Tabela (agregada para o tipo selecionado)
        render_results_table(filt, rule, entry_type)

    # Renderizacao dos blocos na ordem BACK depois LAY, agrupando cross charts junto
    render_breakdown_charts(filt, _filt_display, entry_type, x_axis_mode, ref_factor)


if __name__ == "__main__":
    main()
