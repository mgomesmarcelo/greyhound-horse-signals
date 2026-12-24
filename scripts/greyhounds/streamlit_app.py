import datetime
import io
import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import re
import altair as alt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.core.auth import require_login
from src.greyhounds.config import settings
from src.greyhounds.config import RULE_LABELS, RULE_LABELS_INV, ENTRY_TYPE_LABELS, SOURCE_LABELS, SOURCE_LABELS_INV
from src.greyhounds.utils.text import normalize_track_name
from src.core.units import get_ref_factor, get_scale, get_col, to_bool_series
from scripts.greyhounds.stop_loss import apply_daily_stop_loss
from src.core.strategy_csv import parse_strategies_csv, _is_likely_marketfeeder_statement_csv
from src.greyhounds.dashboard.data import (
    _RACE_TIME_ISO_FORMAT,
    _build_category_index,
    _get_signals_mtime,
    load_signals_enriched,
)
from src.greyhounds.dashboard.metrics import (
    _calc_drawdown_series,
    compute_export_pnl_roi,
    _compute_summary_metrics,
)
from src.greyhounds.dashboard.filters import (
    _apply_filters_to_df_filtered,
    _build_mask_from_strategy,
    _get_dates_in_range_from_state,
    _rule_label_to_slug,
)
from src.greyhounds.dashboard.strategies import (
    CORE_STATE_KEYS,
    RULE_EXTRA_KEYS,
    _apply_strategy_to_state,
    _build_consolidated_df_by_groups,
    _format_strategy_line,
    get_current_strategy_snapshot,
    get_group_key,
    _hash_uploaded_file,
    _make_dedup_key,
    strategies_list_to_csv_bytes,
    strategy_to_csv_bytes,
    _visualize_label,
)
from src.greyhounds.dashboard.statement import parse_marketfeeder_statement
from src.greyhounds.dashboard.charts import (
    _render_bsp_range_perf,
    _render_cross_nr_category,
    _render_cross_nr_track,
    _render_forecast_rank_perf,
    _render_hour_bucket_perf,
    _render_small_charts,
    _render_trap_perf,
    _render_weekday_perf,
)
from src.greyhounds.dashboard.panels import (
    _render_base_amount_input,
    render_block,
    _render_monthly_table,
)


# Fator de referência usado quando não há dados carregados.
DEFAULT_REF_FACTOR: float = 10.0


def _reset_rule_dependent_state() -> None:
    keys_to_clear = [
        "date_start_input", "date_end_input", "date_range_slider",
        "dates_range", "dates_ms", "tracks_ms", "num_runners_ms", "cats_ms",
        "subcats_ms", "sel_num_runners", "sel_cats", "sel_subcats",
        "bsp_low", "bsp_high", "bsp_slider", "forecast_rank_ms",
        "value_ratio_min", "value_ratio_max", "only_value_bets",
        "weekdays_ms", "sel_weekdays", "hour_bucket_ms", "trap_ms",
    ]
    for key in keys_to_clear:
        st.session_state.pop(key, None)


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


def _value_ratio_stats(df_block: pd.DataFrame) -> dict[str, float]:
    s = pd.to_numeric(df_block["value_ratio"], errors="coerce")
    s = s.replace([float("inf"), float("-inf")], float("nan")).dropna()
    if s.empty:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "var": float("nan")}
    return {"n": int(len(s)), "mean": float(s.mean()), "std": float(s.std()), "var": float(s.var())}


def _pnl_return_stats(df_block: pd.DataFrame) -> dict[str, float]:
    pnl_series = get_col(df_block, "pnl_stake_ref", "pnl_stake_fixed_10")
    s = pd.to_numeric(pnl_series, errors="coerce")
    s = s.replace([float("inf"), float("-inf")], float("nan")).dropna()
    if s.empty:
        return {"n": 0, "mean_return": float("nan"), "std_return": float("nan"), "var": float("nan")}
    return {
        "n": int(len(s)),
        "mean_return": float(s.mean()),
        "std_return": float(s.std()),
        "var": float(s.var()),
    }


def init_session_state():
    """Cria no session_state as chaves que o app usa, com o valor inicial."""
    if "consolidated_strategies" not in st.session_state:
        st.session_state["consolidated_strategies"] = []
    if "visualize_mode" not in st.session_state:
        st.session_state["visualize_mode"] = "Consolidado (Tudo)"
    if "pending_strategy_import" not in st.session_state:
        st.session_state["pending_strategy_import"] = None
    if "last_import_hash" not in st.session_state:
        st.session_state["last_import_hash"] = None
    if "import_in_progress" not in st.session_state:
        st.session_state["import_in_progress"] = False
    if "last_consolidated_import_hash" not in st.session_state:
        st.session_state["last_consolidated_import_hash"] = None
    if "consolidated_import_hashes" not in st.session_state:
        st.session_state["consolidated_import_hashes"] = set()
    if "pending_clear_consolidated" not in st.session_state:
        st.session_state["pending_clear_consolidated"] = False
    if "pending_restore_filters" not in st.session_state:
        st.session_state["pending_restore_filters"] = False
    if "import_uploader_nonce" not in st.session_state:
        st.session_state["import_uploader_nonce"] = 0
    if "consolidated_uploader_nonce" not in st.session_state:
        st.session_state["consolidated_uploader_nonce"] = 0
    if "applied_strategy" not in st.session_state:
        st.session_state["applied_strategy"] = None
        if "pending_remove_consolidated" not in st.session_state:
            st.session_state["pending_remove_consolidated"] = None
    if "mf_bets_df" not in st.session_state:
        st.session_state["mf_bets_df"] = pd.DataFrame()
    if "mf_market_pl_df" not in st.session_state:
        st.session_state["mf_market_pl_df"] = pd.DataFrame()
    if "mf_loaded" not in st.session_state:
        st.session_state["mf_loaded"] = False
    if "last_mf_statement_hash" not in st.session_state:
        st.session_state["last_mf_statement_hash"] = None
    if "mf_commission_total" not in st.session_state:
        st.session_state["mf_commission_total"] = 0.0
    if "show_internal_signals_table" not in st.session_state:
        st.session_state["show_internal_signals_table"] = False
    if "stop_loss_enabled" not in st.session_state:
        st.session_state["stop_loss_enabled"] = False
    if "stop_loss_threshold" not in st.session_state:
        st.session_state["stop_loss_threshold"] = 10.0


def apply_pending_actions():
    """Aplica o que foi pedido na execução anterior (importar estratégia, limpar ou remover consolidadas,
    restaurar filtros), antes de criar qualquer widget."""
    if st.session_state.get("pending_strategy_import") is not None:
        strategy_dict = st.session_state["pending_strategy_import"]
        _apply_strategy_to_state(strategy_dict)
        imported_rule_slug = _rule_label_to_slug(strategy_dict.get("rule_select_label", ""))
        keep_keys = (
            frozenset(["strategy_name", "created_at", "import_filename", "rule_select_label", "source_select_label", "market", "entry_type"])
            | frozenset(CORE_STATE_KEYS)
            | frozenset(RULE_EXTRA_KEYS.get(imported_rule_slug, []))
        )
        st.session_state["applied_strategy"] = {k: v for k, v in strategy_dict.items() if k in keep_keys}
        st.session_state["pending_strategy_import"] = None
        st.session_state["import_in_progress"] = False
        st.session_state["import_feedback"] = "Estrategia aplicada com sucesso"

    # Processar clear consolidado ANTES de qualquer widget (evita StreamlitAPIException)
    if st.session_state.get("pending_clear_consolidated"):
        st.session_state["consolidated_strategies"] = []
        st.session_state["visualize_mode"] = "Consolidado (Tudo)"
        st.session_state["applied_strategy"] = None
        st.session_state.pop("consolidated_union_result", None)
        _reset_rule_dependent_state()
        st.session_state["import_uploader_nonce"] = st.session_state.get("import_uploader_nonce", 0) + 1
        st.session_state["consolidated_uploader_nonce"] = st.session_state.get("consolidated_uploader_nonce", 0) + 1
        st.session_state["last_import_hash"] = None
        st.session_state["import_in_progress"] = False
        st.session_state["last_consolidated_import_hash"] = None
        st.session_state["consolidated_import_hashes"] = set()
        st.session_state["pending_strategy_import"] = None
        st.session_state["pending_clear_consolidated"] = False
        st.session_state["import_feedback"] = "Consolidadas limpas"

    # Restaurar filtros pendente (antes de qualquer widget)
    if st.session_state.get("pending_restore_filters"):
        _reset_rule_dependent_state()
        st.session_state["applied_strategy"] = None
        st.session_state["import_uploader_nonce"] = st.session_state.get("import_uploader_nonce", 0) + 1
        st.session_state["last_import_hash"] = None
        st.session_state["import_in_progress"] = False
        st.session_state["pending_strategy_import"] = None
        st.session_state["pending_restore_filters"] = False
        st.session_state["import_feedback"] = "Filtros restaurados"

    # Remover uma estrategia do consolidado (marcado por callback; processar aqui para nao chamar st.rerun() no callback)
    remove_key = st.session_state.get("pending_remove_consolidated")
    if remove_key is not None:
        L = st.session_state.get("consolidated_strategies", [])
        idx = remove_key if isinstance(remove_key, int) else None
        if idx is not None and 0 <= idx < len(L):
            del st.session_state["consolidated_strategies"][idx]
        st.session_state.pop("consolidated_union_result", None)
        st.session_state["pending_remove_consolidated"] = None
        if not st.session_state.get("consolidated_strategies"):
            st.session_state["visualize_mode"] = "Consolidado (Tudo)"
            _reset_rule_dependent_state()
            st.session_state["consolidated_uploader_nonce"] = st.session_state.get("consolidated_uploader_nonce", 0) + 1
            st.session_state["last_consolidated_import_hash"] = None
            st.session_state["consolidated_import_hashes"] = set()
        st.rerun()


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


def render_daily_entries_view(col_gen):
    """Monitor de entradas do dia: as dicas geradas para o robô na data escolhida."""
    if col_gen.button("🔄 Gerar Sinais de Hoje", use_container_width=True, key="btn_force_gen_sinais"):
        import subprocess
        sport_sel = "greyhounds" if st.session_state.get("radio_sport_entradas", "Galgos") == "Galgos" else "horses"
        with st.spinner("Gerando sinais..."):
            subprocess.run([sys.executable, "scripts/generate_daily_entries.py", "--sport", sport_sel])
        st.rerun()
    st.markdown("Visualize de forma rápida e leve todos os sinais gerados pelo robô para o dia.")

    c_sport, c_date = st.columns([1, 1])
    with c_sport:
        sport_pt = st.radio("🎯 Selecione o Esporte", ["Galgos", "Cavalos"], horizontal=True, key="radio_sport_entradas")
        sport = "greyhounds" if sport_pt == "Galgos" else "horses"

    with c_date:
        selected_date = st.date_input("📅 Data dos Sinais", datetime.date.today(), key="date_entradas")

    date_str = selected_date.isoformat()
    tips_dir = PROJECT_ROOT / "data" / "daily_tips" / sport

    st.divider()

    if not tips_dir.exists():
        st.info(f"📁 O diretório de entradas para {sport_pt} não existe ainda ou está vazio.")
    else:
        cons_file = tips_dir / f"{date_str}_CONSOLIDADO.csv"
        if cons_file.exists():
            try:
                df_s = pd.read_csv(cons_file, dtype={"MarketId": str})
                if df_s.empty:
                    st.warning(f"O arquivo `{cons_file.name}` foi encontrado, mas está vazio.")
                else:
                    c_f1, c_f2 = st.columns(2)
                    with c_f1:
                        if "EventName" in df_s.columns:
                            tracks_s = sorted(df_s["EventName"].dropna().unique().tolist())
                            sel_tracks_s = st.multiselect("🔍 Filtrar por Pista", tracks_s, placeholder="Todas as pistas...", key="ms_tracks_s")
                        else:
                            sel_tracks_s = []
                    with c_f2:
                        if "BetType" in df_s.columns:
                            bet_types_s = sorted(df_s["BetType"].dropna().unique().tolist())
                            sel_bets_s = st.multiselect("🔍 Filtrar por Tipo", bet_types_s, placeholder="Back/Lay...", key="ms_bets_s")
                        else:
                            sel_bets_s = []

                    df_view = df_s.copy()
                    if sel_tracks_s and "EventName" in df_view.columns:
                        df_view = df_view[df_view["EventName"].isin(sel_tracks_s)]
                    if sel_bets_s and "BetType" in df_view.columns:
                        df_view = df_view[df_view["BetType"].isin(sel_bets_s)]

                    cols_to_show = ["StartTime", "MarketId", "MarketType", "EventName", "SelectionName", "BetType", "MinPrice", "MaxPrice", "Provider"]
                    cols_to_show = [c for c in cols_to_show if c in df_view.columns]

                    df_display = df_view[cols_to_show]

                    st.success(f"**{len(df_view)}** entradas encontradas para {sport_pt} em {date_str}.")
                    st.dataframe(df_display, use_container_width=True, hide_index=True, height=600)
            except Exception as e:
                st.error(f"Erro ao ler o arquivo consolidado: {e}")
        else:
            st.info(f"Nenhum arquivo consolidado encontrado para **{date_str}** em **{sport_pt}**.")
            all_files_today = list(tips_dir.glob(f"{date_str}_*.csv"))
            if all_files_today:
                st.write("Foram encontrados os seguintes arquivos individuais:")
                for f in all_files_today:
                    st.code(f.name)
            else:
                st.write("Nenhuma entrada de robô gerada para esse dia.")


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


def render_export_buttons(
    market, entry_type, selected_source_label, selected_rule_label, export_pnl, export_roi,
    is_consolidated,
):
    """Botões de exportar a estratégia atual e, no modo consolidado, as consolidadas."""
    snapshot = get_current_strategy_snapshot(
        selected_rule_label, selected_source_label, market, entry_type,
        pnl=export_pnl, roi=export_roi,
    )
    csv_bytes = strategy_to_csv_bytes(snapshot)
    st.download_button(
        "Exportar estrategia (CSV)",
        data=csv_bytes,
        file_name="estrategia.csv",
        mime="text/csv",
        key="export_strategy_btn",
        disabled=is_consolidated,
    )
    if is_consolidated:
        st.caption("Consolidado ativo: para exportar combinacoes use 'Exportar consolidadas (CSV)'.")
        consolidated_list = st.session_state.get("consolidated_strategies", [])
        csv_cons_bytes = strategies_list_to_csv_bytes(consolidated_list)
        st.download_button(
            "Exportar consolidadas (CSV)",
            data=csv_cons_bytes,
            file_name="consolidado_estrategias.csv",
            mime="text/csv",
            key="export_consolidated_btn",
        )
    return snapshot, csv_bytes


def render_strategy_import(is_consolidated):
    """Campo de importar uma estratégia (CSV)."""
    if is_consolidated:
        st.session_state["import_uploader_nonce"] = st.session_state.get("import_uploader_nonce", 0) + 1
        st.session_state["last_import_hash"] = None
        st.session_state["import_in_progress"] = False
        st.session_state["pending_strategy_import"] = None
        _strategy_uploader_key = f"import_strategy_csv_{st.session_state['import_uploader_nonce']}"
        st.file_uploader("Importar estrategia (CSV)", type=["csv"], key=_strategy_uploader_key, disabled=True)
        st.warning("Consolidado ativo: para aplicar estrategia unica, limpe as consolidadas.")
    else:
        _strategy_uploader_key = f"import_strategy_csv_{st.session_state['import_uploader_nonce']}"
        uploaded_single = st.file_uploader("Importar estrategia (CSV)", type=["csv"], key=_strategy_uploader_key)
        if uploaded_single is None:
            st.session_state["last_import_hash"] = None
            st.session_state["import_in_progress"] = False
        else:
            data = uploaded_single.getvalue()
            filename = uploaded_single.name
            h = _hash_uploaded_file(io.BytesIO(data))
            last_h = st.session_state.get("last_import_hash")
            in_progress = st.session_state.get("import_in_progress", False)
            if last_h == h and not in_progress:
                pass
            else:
                if _is_likely_marketfeeder_statement_csv(data):
                    st.session_state["import_feedback"] = "Esse arquivo parece ser um statement do MarketFeeder. Use o uploader de statement."
                else:
                    strategies = parse_strategies_csv(io.BytesIO(data))
                    if strategies:
                        for d in strategies:
                            d["import_filename"] = filename
                        st.session_state["pending_strategy_import"] = strategies[0]
                        st.session_state["last_import_hash"] = h
                        st.session_state["import_in_progress"] = True
                        st.rerun()


def render_consolidated_import():
    """Campo de importar várias estratégias para o modo consolidado."""
    _consolidated_uploader_key = f"import_consolidated_csv_{st.session_state['consolidated_uploader_nonce']}"
    uploaded_consolidated = st.file_uploader(
        "Importar consolidadas (CSV)", type=["csv"], key=_consolidated_uploader_key, accept_multiple_files=True
    )
    uploaded_files = uploaded_consolidated if isinstance(uploaded_consolidated, list) else ([uploaded_consolidated] if uploaded_consolidated else [])
    if uploaded_files:
        hashes = st.session_state.get("consolidated_import_hashes", set())
        any_new = False
        skipped_statement = False
        for uf in uploaded_files:
            data = uf.getvalue()
            if _is_likely_marketfeeder_statement_csv(data):
                skipped_statement = True
                continue
            h = _hash_uploaded_file(io.BytesIO(data))
            if h in hashes:
                continue
            strategies = parse_strategies_csv(io.BytesIO(data))
            if strategies:
                for d in strategies:
                    d["import_filename"] = uf.name
                    try:
                        gk = get_group_key(d)
                        region, source, market, rule = gk
                        signals_mtime = _get_signals_mtime(region, source, market, rule)
                        df_strat = load_signals_enriched(region=region, source=source, market=market, rule=rule, signals_mtime=signals_mtime)
                        if not df_strat.empty:
                            if "is_green" in df_strat.columns:
                                df_strat["is_green"] = to_bool_series(df_strat["is_green"])
                            elif "win_lose" in df_strat.columns:
                                win_numeric = pd.to_numeric(df_strat["win_lose"], errors="coerce")
                                entry_series = df_strat.get("entry_type", pd.Series(dtype=str)).astype(str)
                                df_strat["is_green"] = False
                                df_strat.loc[entry_series == "back", "is_green"] = win_numeric.loc[entry_series == "back"] == 1
                                df_strat.loc[entry_series == "lay", "is_green"] = win_numeric.loc[entry_series == "lay"] == 0
                            mask = _build_mask_from_strategy(df_strat, d)
                            df_sel = df_strat[mask] if mask is not None else df_strat.iloc[0:0]
                            if "is_green" in df_sel.columns:
                                greens = df_sel["is_green"].sum()
                                reds = len(df_sel) - greens
                                d["_greens"] = int(greens)
                                d["_reds"] = int(reds)
                    except Exception:
                        pass
                st.session_state["consolidated_strategies"] = st.session_state.get("consolidated_strategies", []) + strategies
                hashes.add(h)
                any_new = True
        st.session_state["consolidated_import_hashes"] = hashes
        if skipped_statement:
            st.session_state["import_feedback"] = "Um ou mais arquivos parecem ser statement do MarketFeeder; use o uploader de statement."
        if any_new:
            st.session_state.pop("consolidated_union_result", None)
            st.rerun()


def render_statement_import():
    """Campo de importar o extrato (statement) da MarketFeeder."""
    mf_uploader_key = "import_marketfeeder_statement_csv"
    uploaded_mf = st.file_uploader("Importar statement MarketFeeder (CSV)", type=["csv"], key=mf_uploader_key)
    if uploaded_mf is not None:
        data_mf = uploaded_mf.getvalue()
        mf_hash = _hash_uploaded_file(io.BytesIO(data_mf))
        last_mf_hash = st.session_state.get("last_mf_statement_hash")
        if mf_hash != last_mf_hash:
            try:
                df_mf_bets, df_mf_pl, total_comm = parse_marketfeeder_statement(data_mf)
                st.session_state["mf_bets_df"] = df_mf_bets
                st.session_state["mf_market_pl_df"] = df_mf_pl
                st.session_state["mf_commission_total"] = total_comm
                st.session_state["mf_loaded"] = True
                st.session_state["last_mf_statement_hash"] = mf_hash
                st.rerun()
            except Exception as e:
                st.session_state["import_feedback"] = f"Erro ao ler statement: {e}"


def render_robot_save(snapshot, csv_bytes, is_consolidated):
    """Seção que salva a estratégia atual na pasta do robô."""
    st.divider()
    st.subheader("🤖 Automação do Robô (Entradas de Hoje)")
    st.write("Salve a estratégia que você acabou de configurar acima na pasta do robô. Toda madrugada, o robô irá gerar os sinais de HOJE automaticamente com base nessas estratégias salvas.")
    if st.button("Salvar Estratégia Atual para o Robô", disabled=is_consolidated):
            from pathlib import Path
            bot_dir = Path("config/bot_strategies/greyhounds")
            bot_dir.mkdir(parents=True, exist_ok=True)
            strat_name = snapshot.get("strategy_name", "Estrategia")
            safe_name = "".join(c for c in strat_name if c.isalnum() or c in (' ', '_')).replace(' ', '_')
            if not safe_name:
                safe_name = "Estrategia"
            filename = f"{safe_name}.csv"
            out_path = bot_dir / filename
            with open(out_path, "wb") as f:
                f.write(csv_bytes)
            st.success(f"Estratégia salva para o Robô em: {bot_dir.name}/{filename}")
    st.divider()


def render_strategy_banner(is_consolidated):
    """Resumo do modo consolidado (com a lista de estratégias) ou da estratégia aplicada."""
    if is_consolidated:
        n_strat = len(st.session_state.get("consolidated_strategies", []))
        consolidated_strategies_for_banner = st.session_state.get("consolidated_strategies", [])
        _union_result = _build_consolidated_df_by_groups(consolidated_strategies_for_banner)
        st.session_state["consolidated_union_result"] = _union_result
        _tb, _ta, _ov = _union_result[1], _union_result[2], _union_result[3]
        st.info(
            f"Consolidado ativo ({n_strat} estrategias). Para editar filtros ou aplicar uma estrategia unica, limpe as consolidadas. "
            f"Sinais: {_tb} | Unicos: {_ta} | Sobreposicao: {_ov}"
        )
        visualize_options = ["Consolidado (Tudo)", "Consolidado (So BACK)", "Consolidado (So LAY)"]
        for s in st.session_state.get("consolidated_strategies", []):
            visualize_options.append(_visualize_label(s))
        current_viz = st.session_state.get("visualize_mode", "Consolidado (Tudo)")
        if current_viz not in visualize_options:
            st.session_state["visualize_mode"] = "Consolidado (Tudo)"
        st.selectbox("Visualizar", visualize_options, key="visualize_mode")
        consolidated = st.session_state.get("consolidated_strategies", [])
        n = len(consolidated)
        with st.expander(f"Estrategias consolidadas ({n})", expanded=(n > 0)):
            for i, s in enumerate(consolidated):
                gk = get_group_key(s)
                st.caption(f"source/market/rule: {gk[0]} / {gk[1]} / {gk[2]}")
                col_resumo, col_btn = st.columns([0.85, 0.15])
                with col_resumo:
                    st.markdown(_format_strategy_line(s))
                with col_btn:
                    st.button(
                        "Remover",
                        key=f"remove_cons_{i}",
                        on_click=lambda idx=i: st.session_state.update({"pending_remove_consolidated": idx}),
                    )
    elif st.session_state.get("applied_strategy") is not None:
        ap = st.session_state["applied_strategy"]
        with st.expander("Estrategia aplicada", expanded=True):
            st.markdown(_format_strategy_line(ap))


def render_debug_info(df, source, market, rule):
    """Expander de debug do carregamento de sinais."""
    with st.expander("Debug (carregamento de sinais)", expanded=False):
        st.write("PROCESSED_SIGNALS_DIR:", str(settings.PROCESSED_SIGNALS_DIR))
        st.write("Selecionado:", {"source": source, "market": market, "rule": rule})
        expected = settings.PROCESSED_SIGNALS_DIR / f"signals_{source}_{market}_{rule}.parquet"
        st.write("Esperado:", str(expected), "exists=", expected.exists())
        st.write("df.shape:", df.shape)
        st.write("df.columns(sample):", list(df.columns)[:80])


def render_statement_section():
    """Resultados do extrato da MarketFeeder importado."""
    mf_bets = st.session_state.get("mf_bets_df", pd.DataFrame())
    mf_pl = st.session_state.get("mf_market_pl_df", pd.DataFrame())
    st.warning("Statement importado: a tabela abaixo vem do MarketFeeder. A tabela interna vem do dataset de sinais.")
    if not mf_bets.empty:
        sinais = len(mf_bets)
        profit_series = pd.to_numeric(mf_bets["profit"], errors="coerce").fillna(0)
        stake_series = pd.to_numeric(mf_bets["stake"], errors="coerce").fillna(0)
        greens = int((profit_series > 0).sum())
        reds = int((profit_series <= 0).sum())
        pnl_bruto = float(profit_series.sum())
        commission = float(st.session_state.get("mf_commission_total", 0.0))
        pnl = pnl_bruto + commission
        total_stake = float(stake_series.sum())
        roi = (pnl / total_stake) if total_stake > 0 else 0.0
        drawdown = _calc_drawdown_series(profit_series)
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            st.metric("Sinais (statement)", sinais)
        with c2:
            st.metric("Greens", greens)
        with c3:
            st.metric("Reds", reds)
        with c4:
            st.metric("PnL (liquido)", f"{pnl:.2f}")
        with c5:
            st.metric("ROI (liquido)", f"{roi:.2%}")
        with c6:
            st.metric("Drawdown", f"{drawdown:.2f}")
        if commission != 0:
            st.caption(f"Comissao descontada: {commission:.2f}. PnL bruto apostas: {pnl_bruto:.2f}.")
        st.subheader("Resultados (statement)")
        st.dataframe(
            mf_bets[["placed_dt", "track_clean", "off_time", "grade_distance", "selection_trap", "selection_name", "stake", "price", "profit", "trigger"]].rename(columns={"track_clean": "track"}),
            use_container_width=True,
        )
    if not mf_pl.empty:
        with st.expander("Market P/L (statement)", expanded=False):
            st.dataframe(mf_pl, use_container_width=True)
    st.checkbox(
        "Exibir tabela interna (sinais)",
        key="show_internal_signals_table",
        help="Quando ativo, exibe a tabela de resultados gerada a partir do dataset de sinais (fonte interna).",
    )
    if st.button("Limpar statement", key="clear_mf_statement_btn"):
        st.session_state["mf_bets_df"] = pd.DataFrame()
        st.session_state["mf_market_pl_df"] = pd.DataFrame()
        st.session_state["mf_commission_total"] = 0.0
        st.session_state["mf_loaded"] = False
        st.session_state["last_mf_statement_hash"] = None
        st.rerun()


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


def render_value_ratio_dispersion(filt, _filt_display, entry_type):
    """Dispersão do value_ratio."""
    st.subheader("Dispersao do value_ratio")
    if entry_type == "both":
        df_back = _filt_display[_filt_display["entry_type"] == "back"]
        s_back = _value_ratio_stats(df_back)
        st.markdown("**BACK**")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("n (quantidade de apostas)", s_back["n"])
        with c2:
            st.metric("mean (média do value_ratio)", f"{s_back['mean']:.4f}" if not pd.isna(s_back["mean"]) else "-")
        with c3:
            st.metric("std (desvio padrão)", f"{s_back['std']:.4f}" if not pd.isna(s_back["std"]) else "-")
        with c4:
            st.metric("var (variância)", f"{s_back['var']:.4f}" if not pd.isna(s_back["var"]) else "-")
    else:
        s = _value_ratio_stats(filt)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("n (quantidade de apostas)", s["n"])
        with c2:
            st.metric("mean (média do value_ratio)", f"{s['mean']:.4f}" if not pd.isna(s["mean"]) else "-")
        with c3:
            st.metric("std (desvio padrão)", f"{s['std']:.4f}" if not pd.isna(s["std"]) else "-")
        with c4:
            st.metric("var (variância)", f"{s['var']:.4f}" if not pd.isna(s["var"]) else "-")


def render_pnl_dispersion(filt, _filt_display, entry_type):
    """Dispersão do retorno por aposta."""
    st.subheader("Dispersao do retorno por aposta (pnl_stake_ref)")
    if entry_type == "both":
        df_back = _filt_display[_filt_display["entry_type"] == "back"]
        s_back = _pnl_return_stats(df_back)
        st.markdown("**BACK**")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("n (quantidade de apostas)", s_back["n"])
        with c2:
            st.metric("mean (retorno médio por bet)", f"{s_back['mean_return']:.4f}" if not pd.isna(s_back["mean_return"]) else "-")
        with c3:
            st.metric("std (volatilidade por bet)", f"{s_back['std_return']:.4f}" if not pd.isna(s_back["std_return"]) else "-")
        with c4:
            st.metric("var (variância)", f"{s_back['var']:.4f}" if not pd.isna(s_back["var"]) else "-")
    else:
        s = _pnl_return_stats(filt)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("n (quantidade de apostas)", s["n"])
        with c2:
            st.metric("mean (retorno médio por bet)", f"{s['mean_return']:.4f}" if not pd.isna(s["mean_return"]) else "-")
        with c3:
            st.metric("std (volatilidade por bet)", f"{s['std_return']:.4f}" if not pd.isna(s["std_return"]) else "-")
        with c4:
            st.metric("var (variância)", f"{s['var']:.4f}" if not pd.isna(s["var"]) else "-")


def render_both_results(
    _filt_display, rule, x_axis_mode, _stop_enabled, _stop_threshold, ref_factor, _has_pnl_col,
    is_consolidated,
):
    """Resultados de back e de lay (tipo de entrada 'ambos')."""
    render_block(
        "Resultados BACK",
        _filt_display[_filt_display["entry_type"] == "back"],
        "back",
        rule=rule,
        x_axis_mode=x_axis_mode,
        stop_enabled=_stop_enabled,
        stop_threshold=_stop_threshold,
        ref_factor=ref_factor,
    )
    def _render_dispersao_lay() -> None:
        if "value_ratio" in _filt_display.columns and not _filt_display.empty:
            st.subheader("Dispersao do value_ratio")
            st.markdown("**LAY**")
            s_lay = _value_ratio_stats(_filt_display[_filt_display["entry_type"] == "lay"])
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("n (quantidade de apostas)", s_lay["n"])
            with c2:
                st.metric("mean (média do value_ratio)", f"{s_lay['mean']:.4f}" if not pd.isna(s_lay["mean"]) else "-")
            with c3:
                st.metric("std (desvio padrão)", f"{s_lay['std']:.4f}" if not pd.isna(s_lay["std"]) else "-")
            with c4:
                st.metric("var (variância)", f"{s_lay['var']:.4f}" if not pd.isna(s_lay["var"]) else "-")
        if _has_pnl_col:
            st.subheader("Dispersao do retorno por aposta (pnl_stake_ref)")
            st.markdown("**LAY**")
            s_lay_pnl = _pnl_return_stats(_filt_display[_filt_display["entry_type"] == "lay"])
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("n (quantidade de apostas)", s_lay_pnl["n"])
            with c2:
                st.metric("mean (retorno médio por bet)", f"{s_lay_pnl['mean_return']:.4f}" if not pd.isna(s_lay_pnl["mean_return"]) else "-")
            with c3:
                st.metric("std (volatilidade por bet)", f"{s_lay_pnl['std_return']:.4f}" if not pd.isna(s_lay_pnl["std_return"]) else "-")
            with c4:
                st.metric("var (variância)", f"{s_lay_pnl['var']:.4f}" if not pd.isna(s_lay_pnl["var"]) else "-")
    render_block(
        "Resultados LAY",
        _filt_display[_filt_display["entry_type"] == "lay"],
        "lay",
        extra_after_subheader=_render_dispersao_lay,
        rule=rule,
        x_axis_mode=x_axis_mode,
        stop_enabled=_stop_enabled,
        stop_threshold=_stop_threshold,
        ref_factor=ref_factor,
    )
    if not is_consolidated:
        base_amount_both = float(st.session_state.get("base_amount", 1.0))
        s_back = _compute_summary_metrics(_filt_display[_filt_display["entry_type"] == "back"], "back", base_amount_both, ref_factor=ref_factor)
        s_lay = _compute_summary_metrics(_filt_display[_filt_display["entry_type"] == "lay"], "lay", base_amount_both, ref_factor=ref_factor)
        total_pnl_both = s_back["pnl_stake"] + s_lay["pnl_stake"]
        total_base_both = s_back["base_stake"] + s_lay["base_stake"]
        st.session_state["export_pnl"] = total_pnl_both
        st.session_state["export_roi"] = (total_pnl_both / total_base_both * 100.0) if total_base_both > 0 else 0.0


def render_summary_metrics(filt, entry_type, ref_factor, is_consolidated):
    """Métricas do tipo de entrada escolhido: sinais, stake e, no lay, liability."""
    summary = _compute_summary_metrics(filt, entry_type, float(st.session_state.get("base_amount", 1.0)), ref_factor=ref_factor)
    # Linha 1: Pistas, Sinais, Greens, Reds, Media BSP, Assertividade
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.metric("Pistas", summary["tracks"])
    with c2:
        st.metric("Sinais", summary["signals"])
    with c3:
        st.metric("Greens", summary["greens"])
    with c4:
        st.metric("Reds", summary["reds"])
    with c5:
        st.metric("Media BSP Alvo", f"{summary['avg_bsp']:.2f}")
    with c6:
        st.metric("Assertividade", f"{summary['accuracy']:.2%}")

    # Recalcula fatores apos possivel alteracao do input
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = get_scale(base_amount, ref_factor)
    summary = _compute_summary_metrics(filt, entry_type, base_amount, ref_factor=ref_factor)
    total_base_stake = summary["base_stake"]
    total_pnl_stake = summary["pnl_stake"]
    roi_stake = summary["roi_stake"]
    drawdown_stake = summary["drawdown_stake"]
    if not is_consolidated:
        st.session_state["export_pnl"] = total_pnl_stake
        st.session_state["export_roi"] = (roi_stake * 100.0) if roi_stake is not None else None

    # Linha 2: Stake(10)
    st.subheader(f"Stake (valor fixo {base_amount:.2f})")
    st.markdown(
        """
            <style>
            #stake-row [data-testid="stHorizontalBlock"] { gap: 0.25rem !important; }
            #stake-row [data-testid="column"] { padding-left: 0.25rem !important; padding-right: 0.25rem !important; }
            </style>
            """,
        unsafe_allow_html=True,
    )
    st.markdown('<div id="stake-row">', unsafe_allow_html=True)
    s1, s2, s3, s4, s5 = st.columns(5)
    with s1:
        st.metric(" Base (Stake)", f"{total_base_stake:.2f}")
    with s2:
        st.metric("PnL Stake", f"{total_pnl_stake:.2f}")
    with s3:
        st.metric("ROI Stake", f"{roi_stake:.2%}")
    min_pnl_global = summary["min_pnl_stake"]
    with s4:
        st.metric("Menor PnL acumulado", f"{min_pnl_global:.2f}")
    with s5:
        st.metric("Drawdown máximo (Stake)", f"{drawdown_stake:.2f}")
    st.markdown('</div>', unsafe_allow_html=True)

    # Linha 3: Liability(10)  apenas para LAY
    if entry_type == "lay":
        total_stake_liab = summary.get("stake_liab", 0.0)
        total_pnl_liab = summary.get("pnl_liab", 0.0)
        roi_liab = summary.get("roi_liab", 0.0)
        min_pnl_liab = summary.get("min_pnl_liab", 0.0)
        drawdown_liab = summary.get("drawdown_liab", 0.0)
        st.subheader(f"Liability (valor fixo {base_amount:.2f})")
        st.markdown(
            """
                <style>
                #liab-row [data-testid=\"stHorizontalBlock\"] { gap: 0.15rem !important; }
                #liab-row [data-testid=\"column\"] { padding-left: 0.15rem !important; padding-right: 0.15rem !important; }
                </style>
                """,
            unsafe_allow_html=True,
        )
        st.markdown('<div id="liab-row">', unsafe_allow_html=True)
        r1, r2, r3, r4, r5 = st.columns(5)
        with r1:
            st.metric(" Stake (Liability)", f"{total_stake_liab:.2f}")
        with r2:
            st.metric("PnL Liability", f"{total_pnl_liab:.2f}")
        with r3:
            st.metric("ROI Liability", f"{roi_liab:.2%}")
        with r4:
            st.metric("Menor PnL (Liability)", f"{min_pnl_liab:.2f}")
        with r5:
            st.metric("Drawdown max (Liability)", f"{drawdown_liab:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)
    return scale_factor


def render_evolution_charts(
    filt, entry_type, scale_factor, x_axis_mode, _stop_enabled, _stop_threshold,
):
    """Gráficos de evolução do PnL e de drawdown, por dia ou por aposta."""
    plot = filt.copy()
    if not plot.empty:
        plot["ts"] = pd.to_datetime(plot["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
        plot = plot.dropna(subset=["ts"]).sort_values("ts")
        # Sempre calcula agregacao diaria para uso em graficos semanais, mesmo quando o eixo X e "Bet"
        plot["date_only"] = plot["ts"].dt.date
        plot["_pnl_stake"] = get_col(plot, "pnl_stake_ref", "pnl_stake_fixed_10")
        plot["_pnl_liab"] = get_col(plot, "pnl_liability_ref", "pnl_liability_fixed_10")
        daily = plot.groupby("date_only", as_index=False)[["_pnl_stake", "_pnl_liab"]].sum().sort_values("date_only")
        daily["cum_stake"] = (daily["_pnl_stake"] * scale_factor).cumsum()
        daily["cum_liab"] = (daily["_pnl_liab"] * scale_factor).cumsum()

        if x_axis_mode == "Dia":
            plot["date_only"] = plot["ts"].dt.date
            daily = plot.groupby("date_only", as_index=False)[["_pnl_stake", "_pnl_liab"]].sum().sort_values("date_only")
            daily["cum_stake"] = (daily["_pnl_stake"] * scale_factor).cumsum()
            daily["cum_liab"] = (daily["_pnl_liab"] * scale_factor).cumsum()

            with st.expander("Evolucao Stake (PnL acumulado por dia)", expanded=False):
                zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
                ch = (
                    alt.Chart(daily)
                    .mark_line()
                    .encode(
                        x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                        y=alt.Y("cum_stake:Q", title="PnL"),
                    )
                )
                st.altair_chart(alt.layer(zero_line, ch).configure_view(stroke="#888", strokeWidth=1), use_container_width=True)

            # --- Drawdown intradiário por dia (Stake) ---
            plot_intraday = plot.copy()
            plot_intraday = plot_intraday.sort_values("ts").copy()
            plot_intraday["date_only"] = plot_intraday["ts"].dt.date
            plot_intraday["_pnl_stake_scaled"] = plot_intraday["_pnl_stake"] * scale_factor
            plot_intraday["intraday_cum_stake"] = (
                plot_intraday.groupby("date_only")["_pnl_stake_scaled"].cumsum()
            )
            daily_min_stake = (
                plot_intraday.groupby("date_only")["intraday_cum_stake"]
                .min()
                .to_frame("min_intraday_stake")
                .reset_index()
            )
            daily_min_stake["min_intraday_stake"] = daily_min_stake["min_intraday_stake"].clip(upper=0.0)

            daily_close_stake = (
                plot_intraday.groupby("date_only")["intraday_cum_stake"]
                .last()
                .to_frame("close_stake")
                .reset_index()
            )
            stake_dd = daily_min_stake.merge(daily_close_stake, on="date_only", how="left")

            with st.expander("Drawdown Stake por dia (mínimo intradiário)", expanded=False):
                zero_line_dd = (
                    alt.Chart(pd.DataFrame({"y": [0]}))
                    .mark_rule(color="red", strokeWidth=1)
                    .encode(y="y:Q")
                )
                layer_list_dd = [zero_line_dd]
                if _stop_enabled and _stop_threshold > 0:
                    threshold_y = -float(_stop_threshold) * scale_factor
                    threshold_line_dd = (
                        alt.Chart(pd.DataFrame({"y": [threshold_y]}))
                        .mark_rule(color="orange", strokeWidth=1, strokeDash=[4, 2])
                        .encode(y="y:Q")
                    )
                    layer_list_dd.append(threshold_line_dd)
                min_line = (
                    alt.Chart(stake_dd)
                    .mark_line()
                    .encode(
                        x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                        y=alt.Y(
                            "min_intraday_stake:Q",
                            title="Pior nível intradiário do dia",
                        ),
                    )
                )
                close_line = (
                    alt.Chart(stake_dd)
                    .mark_line()
                    .encode(
                        x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                        y=alt.Y("close_stake:Q"),
                        color=alt.value("#06D6A0"),
                    )
                )
                layer_list_dd.extend([min_line, close_line])
                st.caption("Linha vermelha: zero. Linha laranja tracejada: limiar do stop (quando ativo). O minimo pode atingir o limiar no momento em que o stop e acionado.")
                st.altair_chart(
                    alt.layer(*layer_list_dd).configure_view(stroke="#888", strokeWidth=1),
                    use_container_width=True,
                )

            if entry_type == "lay":
                with st.expander("Evolucao Liability (PnL acumulado por dia)", expanded=False):
                    zero_line2 = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
                    ch2 = (
                        alt.Chart(daily)
                        .mark_line()
                        .encode(
                            x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                            y=alt.Y("cum_liab:Q", title="PnL"),
                        )
                    )
                    st.altair_chart(alt.layer(zero_line2, ch2).configure_view(stroke="#888", strokeWidth=1), use_container_width=True)

                plot_intraday["_pnl_liab_scaled"] = plot_intraday["_pnl_liab"] * scale_factor
                plot_intraday["intraday_cum_liab"] = (
                    plot_intraday.groupby("date_only")["_pnl_liab_scaled"].cumsum()
                )
                daily_min_liab = (
                    plot_intraday.groupby("date_only")["intraday_cum_liab"]
                    .min()
                    .to_frame("min_intraday_liab")
                    .reset_index()
                )
                daily_min_liab["min_intraday_liab"] = daily_min_liab["min_intraday_liab"].clip(upper=0.0)

                daily_close_liab = (
                    plot_intraday.groupby("date_only")["intraday_cum_liab"]
                    .last()
                    .to_frame("close_liab")
                    .reset_index()
                )
                liab_dd = daily_min_liab.merge(daily_close_liab, on="date_only", how="left")

                with st.expander("Drawdown Liability por dia (mínimo intradiário)", expanded=False):
                    zero_line_dd2 = (
                        alt.Chart(pd.DataFrame({"y": [0]}))
                        .mark_rule(color="red", strokeWidth=1)
                        .encode(y="y:Q")
                    )
                    min_line_liab = (
                        alt.Chart(liab_dd)
                        .mark_line()
                        .encode(
                            x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                            y=alt.Y(
                                "min_intraday_liab:Q",
                                title="Pior nível intradiário do dia",
                            ),
                        )
                    )
                    close_line_liab = (
                        alt.Chart(liab_dd)
                        .mark_line()
                        .encode(
                            x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                            y=alt.Y("close_liab:Q"),
                            color=alt.value("#FDE74C"),
                        )
                    )
                    st.altair_chart(
                        alt.layer(zero_line_dd2, min_line_liab, close_line_liab).configure_view(stroke="#888", strokeWidth=1),
                        use_container_width=True,
                    )
        else:
            # Evolucao por sequencia de apostas (ordem temporal)
            plot["bet_idx"] = range(1, len(plot) + 1)
            plot["cum_stake"] = (plot["_pnl_stake"] * scale_factor).cumsum()
            plot["cum_liab"] = (plot["_pnl_liab"] * scale_factor).cumsum()

            with st.expander("Evolucao Stake (PnL acumulado por bet)", expanded=False):
                zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
                ch = (
                    alt.Chart(plot)
                    .mark_line()
                    .encode(
                        x=alt.X("bet_idx:Q", title="Bet #"),
                        y=alt.Y("cum_stake:Q", title="PnL"),
                    )
                )
                st.altair_chart(alt.layer(zero_line, ch).configure_view(stroke="#888", strokeWidth=1), use_container_width=True)

            if entry_type == "lay":
                with st.expander("Evolucao Liability (PnL acumulado por bet)", expanded=False):
                    zero_line2 = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
                    ch2 = (
                        alt.Chart(plot)
                        .mark_line()
                        .encode(
                            x=alt.X("bet_idx:Q", title="Bet #"),
                            y=alt.Y("cum_liab:Q", title="PnL"),
                        )
                    )
                    st.altair_chart(alt.layer(zero_line2, ch2).configure_view(stroke="#888", strokeWidth=1), use_container_width=True)


def render_results_table(filt, rule, entry_type):
    """Tabela de resultados do tipo de entrada escolhido."""
    def _pref(ref_name: str, legacy_name: str) -> str:
        return ref_name if ref_name in filt.columns else legacy_name

    show_cols = [
        "date", "track_name", "category_token", "race_time_iso",
        "num_runners", "total_matched_volume",
        "tf_top1", "tf_top2", "tf_top3",
        "vol_top1", "vol_top2", "vol_top3",
        "second_name_by_volume", "third_name_by_volume",
        "lay_target_name", "lay_target_bsp",
        _pref("stake_ref", "stake_fixed_10"), _pref("liability_from_stake_ref", "liability_from_stake_fixed_10"),
        _pref("stake_for_liability_ref", "stake_for_liability_10"), _pref("liability_ref", "liability_fixed_10"),
        "win_lose", "is_green", _pref("pnl_stake_ref", "pnl_stake_fixed_10"), _pref("pnl_liability_ref", "pnl_liability_fixed_10"),
        _pref("roi_row_stake_ref", "roi_row_stake_fixed_10"), _pref("roi_row_liability_ref", "roi_row_liability_fixed_10"),
        _pref("roi_row_exposure_ref", "roi_row_exposure_fixed_10"),
        "pct_diff_second_vs_third",
    ]
    missing = [c for c in show_cols if c not in filt.columns]
    for c in missing:
        filt[c] = ""

    _vol_cols = [
        "total_matched_volume", "vol_top1", "vol_top2", "vol_top3",
        "second_name_by_volume", "third_name_by_volume", "pct_diff_second_vs_third",
    ]
    if entry_type == "back":
        show_cols = [
            "date", "track_name", "category_token", "race_time_iso",
            "num_runners", "tf_top1", "tf_top2", "tf_top3",
        ]
        if rule != "forecast_odds":
            show_cols += _vol_cols
        show_cols += [
            "back_target_name", "back_target_bsp",
            _pref("stake_ref", "stake_fixed_10"),
            "win_lose", "is_green", _pref("pnl_stake_ref", "pnl_stake_fixed_10"),
            _pref("roi_row_stake_ref", "roi_row_stake_fixed_10"),
        ]
        if rule == "forecast_odds":
            show_cols += ["forecast_rank", "forecast_odds", "forecast_name_clean", "value_ratio", "value_log"]
    else:
        show_cols = [
            "date", "track_name", "category_token", "race_time_iso",
            "num_runners", "tf_top1", "tf_top2", "tf_top3",
        ]
        if rule != "forecast_odds":
            show_cols += _vol_cols
        show_cols += [
            "lay_target_name", "lay_target_bsp",
            _pref("stake_ref", "stake_fixed_10"), _pref("liability_from_stake_ref", "liability_from_stake_fixed_10"),
            _pref("stake_for_liability_ref", "stake_for_liability_10"), _pref("liability_ref", "liability_fixed_10"),
            "win_lose", "is_green", _pref("pnl_stake_ref", "pnl_stake_fixed_10"), _pref("pnl_liability_ref", "pnl_liability_fixed_10"),
            _pref("roi_row_stake_ref", "roi_row_stake_fixed_10"), _pref("roi_row_liability_ref", "roi_row_liability_fixed_10"),
            _pref("roi_row_exposure_ref", "roi_row_exposure_fixed_10"),
        ]
        if rule == "forecast_odds":
            show_cols += ["forecast_rank", "forecast_odds", "forecast_name_clean", "value_ratio", "value_log"]

    missing = [c for c in show_cols if c not in filt.columns]
    for c in missing:
        filt[c] = ""
    table_label = f"Tabela de resultados ({entry_type.upper()})"
    with st.expander(table_label, expanded=False):
        if st.session_state.get("mf_loaded") and not st.session_state.get("show_internal_signals_table"):
            st.caption("Tabela interna oculta. Ative 'Exibir tabela interna (sinais)' para ver.")
        else:
            st.dataframe(filt[show_cols], use_container_width=True)


def render_breakdown_charts(filt, _filt_display, entry_type, x_axis_mode, ref_factor):
    """Gráficos pequenos e cruzamentos: número de corredores por categoria e por pista."""
    if entry_type == "both":
        _render_small_charts(
            _filt_display[_filt_display["entry_type"] == "back"],
            "back",
            x_axis_mode=x_axis_mode,
            ref_factor=ref_factor,
        )
        _render_cross_nr_category(
            _filt_display[_filt_display["entry_type"] == "back"],
            "back",
            x_axis_mode=x_axis_mode,
            ref_factor=ref_factor,
        )
        _render_cross_nr_track(
            _filt_display[_filt_display["entry_type"] == "back"],
            "back",
            x_axis_mode=x_axis_mode,
            ref_factor=ref_factor,
        )
        _render_small_charts(
            _filt_display[_filt_display["entry_type"] == "lay"],
            "lay",
            x_axis_mode=x_axis_mode,
            ref_factor=ref_factor,
        )
        _render_cross_nr_category(
            _filt_display[_filt_display["entry_type"] == "lay"],
            "lay",
            x_axis_mode=x_axis_mode,
            ref_factor=ref_factor,
        )
        _render_cross_nr_track(
            _filt_display[_filt_display["entry_type"] == "lay"],
            "lay",
            x_axis_mode=x_axis_mode,
            ref_factor=ref_factor,
        )
    else:
        _render_small_charts(
            filt[filt["entry_type"] == entry_type],
            entry_type,
            x_axis_mode=x_axis_mode,
            ref_factor=ref_factor,
        )
        _render_cross_nr_category(
            filt[filt["entry_type"] == entry_type],
            entry_type,
            x_axis_mode=x_axis_mode,
            ref_factor=ref_factor,
        )
        _render_cross_nr_track(
            filt[filt["entry_type"] == entry_type],
            entry_type,
            x_axis_mode=x_axis_mode,
            ref_factor=ref_factor,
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
