import sys
import io
import math
import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import re

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.core.auth import require_login
from src.core.strategy_csv import _is_likely_marketfeeder_statement_csv
from src.horses.utils.text import normalize_track_name
from src.horses.dashboard.labels import ENTRY_TYPE_LABELS, HORSE_RULE_LABELS, HORSE_RULE_LABELS_INV
from src.horses.dashboard.data import (
    _RACE_TIME_ISO_FORMAT,
    _build_category_index,
    _build_num_runners_index,
    _get_signals_mtime,
    load_signals_enriched,
)
from src.horses.dashboard.metrics import _calc_drawdown_series, compute_export_pnl_roi
from src.horses.dashboard.filters import (
    DEBUG_DATES,
    NR_BUCKET_LABELS,
    _apply_filters_to_df_filtered,
    _bucket_num_runners,
    _build_mask_from_strategy,
    _compute_hour_bucket_series,
    _get_dates_in_range_from_state,
    _rule_label_to_slug,
)
from src.horses.dashboard.strategies import (
    CORE_STATE_KEYS,
    RULE_EXTRA_KEYS,
    _apply_strategy_to_state,
    _build_consolidated_df_by_groups,
    _format_strategy_line,
    get_current_strategy_snapshot,
    get_group_key,
    _hash_uploaded_file,
    _is_likely_statement_csv,
    _make_dedup_key,
    parse_strategies_csv,
    strategies_list_to_csv_bytes,
    strategy_to_csv_bytes,
    _visualize_label,
)
from src.horses.dashboard.statement import parse_marketfeeder_statement
from src.horses.dashboard.charts import (
    _render_cross_nr_category,
    _render_cross_nr_track,
    _render_small_charts,
)
from src.horses.dashboard.panels import _render_base_amount_input, render_block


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


def _reset_rule_dependent_state() -> None:
    keys_to_clear = [
        "date_start_input",
        "date_end_input",
        "date_range_slider",
        "dates_range",
        "dates_ms",
        "tracks_ms",
        "num_runners_ms",
        "num_runners_bucket_ms",
        "cats_ms",
        "subcats_ms",
        "sel_num_runners",
        "sel_num_runners_bucket",
        "sel_cats",
        "sel_subcats",
        "bsp_low",
        "bsp_high",
        "bsp_slider",
        "weekdays_ms",
        "hour_bucket_ms",
        "forecast_rank_ms",
        "value_ratio_min",
        "value_ratio_max",
        "only_value_bets",
        "leader_min",
    ]
    for key in keys_to_clear:
        st.session_state.pop(key, None)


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


def init_session_state():
    """Cria no session_state as chaves que o app usa, com o valor inicial."""
    if "pending_strategy_import" not in st.session_state:
        st.session_state["pending_strategy_import"] = None
    if "import_feedback" not in st.session_state:
        st.session_state["import_feedback"] = None
    if "import_uploader_nonce" not in st.session_state:
        st.session_state["import_uploader_nonce"] = 0
    if "last_import_hash" not in st.session_state:
        st.session_state["last_import_hash"] = None
    if "consolidated_strategies" not in st.session_state:
        st.session_state["consolidated_strategies"] = []
    if "visualize_mode" not in st.session_state:
        st.session_state["visualize_mode"] = "Consolidado (Tudo)"
    if "last_consolidated_import_hash" not in st.session_state:
        st.session_state["last_consolidated_import_hash"] = None
    if "consolidated_import_hashes" not in st.session_state:
        st.session_state["consolidated_import_hashes"] = set()
    if "pending_clear_consolidated" not in st.session_state:
        st.session_state["pending_clear_consolidated"] = False
    if "pending_restore_filters" not in st.session_state:
        st.session_state["pending_restore_filters"] = False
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
    if "import_in_progress" not in st.session_state:
        st.session_state["import_in_progress"] = False


def apply_pending_actions():
    """Aplica o que foi pedido na execução anterior (limpar ou remover consolidadas, restaurar filtros,
    aplicar estratégia importada), antes dos seletores."""
    if st.session_state.get("pending_clear_consolidated"):
        st.session_state["consolidated_strategies"] = []
        st.session_state["visualize_mode"] = "Consolidado (Tudo)"
        st.session_state["applied_strategy"] = None
        st.session_state.pop("consolidated_union_result", None)
        _reset_rule_dependent_state()
        st.session_state["import_uploader_nonce"] = st.session_state.get("import_uploader_nonce", 0) + 1
        st.session_state["consolidated_uploader_nonce"] = st.session_state.get("consolidated_uploader_nonce", 0) + 1
        st.session_state["last_import_hash"] = None
        st.session_state["last_consolidated_import_hash"] = None
        st.session_state["consolidated_import_hashes"] = set()
        st.session_state["pending_strategy_import"] = None
        st.session_state["pending_clear_consolidated"] = False
        st.session_state["import_feedback"] = "Consolidadas limpas"

    if st.session_state.get("pending_restore_filters"):
        _reset_rule_dependent_state()
        st.session_state["applied_strategy"] = None
        st.session_state["import_uploader_nonce"] = st.session_state.get("import_uploader_nonce", 0) + 1
        st.session_state["last_import_hash"] = None
        st.session_state["pending_strategy_import"] = None
        st.session_state["pending_restore_filters"] = False
        st.session_state["import_feedback"] = "Filtros restaurados"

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

    pending_list = st.session_state.get("pending_strategy_import")
    apply_idx = st.session_state.pop("apply_strategy_index", None)
    if apply_idx is not None and isinstance(pending_list, list) and 0 <= apply_idx < len(pending_list):
        strategy_dict = pending_list[apply_idx]
        _apply_strategy_to_state(strategy_dict)
        keep_keys = frozenset(["strategy_name", "created_at", "import_filename", "rule_select_label", "source_select_label", "provider", "market", "entry_type"]) | frozenset(CORE_STATE_KEYS) | frozenset(RULE_EXTRA_KEYS.get(_rule_label_to_slug(strategy_dict.get("rule_select_label", "")), []))
        st.session_state["applied_strategy"] = {k: v for k, v in strategy_dict.items() if k in keep_keys}
        st.session_state["pending_strategy_import"] = None
        st.session_state["import_feedback"] = "Estrategia aplicada com sucesso"
        st.session_state["import_uploader_nonce"] = st.session_state.get("import_uploader_nonce", 0) + 1
        st.rerun()
    if isinstance(pending_list, list) and len(pending_list) == 1:
        strategy_dict = pending_list[0]
        _apply_strategy_to_state(strategy_dict)
        keep_keys = frozenset(["strategy_name", "created_at", "import_filename", "rule_select_label", "source_select_label", "provider", "market", "entry_type"]) | frozenset(CORE_STATE_KEYS) | frozenset(RULE_EXTRA_KEYS.get(_rule_label_to_slug(strategy_dict.get("rule_select_label", "")), []))
        st.session_state["applied_strategy"] = {k: v for k, v in strategy_dict.items() if k in keep_keys}
        st.session_state["pending_strategy_import"] = None
        st.session_state["import_feedback"] = "Estrategia aplicada com sucesso"
        st.session_state["import_uploader_nonce"] = st.session_state.get("import_uploader_nonce", 0) + 1
        st.rerun()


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


def render_export_buttons(
    market, entry_type, selected_rule_label, source_label, provider, export_pnl, export_roi,
    is_consolidated,
):
    """Botões de exportar a estratégia atual e, no modo consolidado, as consolidadas."""
    snapshot = get_current_strategy_snapshot(
        selected_rule_label, source_label, market, entry_type, provider,
        pnl=export_pnl, roi=export_roi,
    )
    csv_bytes = strategy_to_csv_bytes(snapshot)
    st.download_button(
        "Exportar estrategia (CSV)",
        data=csv_bytes,
        file_name="estrategia_cavalos.csv",
        mime="text/csv",
        key="export_strategy_btn",
        disabled=is_consolidated,
    )
    if is_consolidated:
        st.caption("Consolidado ativo: use 'Exportar consolidadas (CSV)'.")
        consolidated_list = st.session_state.get("consolidated_strategies", [])
        csv_cons_bytes = strategies_list_to_csv_bytes(consolidated_list)
        st.download_button(
            "Exportar consolidadas (CSV)",
            data=csv_cons_bytes,
            file_name="consolidado_estrategias_cavalos.csv",
            mime="text/csv",
            key="export_consolidated_btn",
        )
    return snapshot, csv_bytes


def render_strategy_import(is_consolidated):
    """Campo de importar estratégia (CSV com uma ou várias estratégias)."""
    if is_consolidated:
        st.session_state["import_uploader_nonce"] = st.session_state.get("import_uploader_nonce", 0) + 1
        st.session_state["last_import_hash"] = None
        st.session_state["import_in_progress"] = False
        st.session_state["pending_strategy_import"] = None
        _strategy_uploader_key = f"import_strategy_csv_{st.session_state['import_uploader_nonce']}"
        st.file_uploader("Importar estrategia (CSV)", type=["csv"], key=_strategy_uploader_key, disabled=True)
        st.warning("Consolidado ativo: limpe as consolidadas para aplicar estrategia unica.")
    else:
        _strategy_uploader_key = f"import_strategy_csv_{st.session_state.get('import_uploader_nonce', 0)}"
        uploaded_single = st.file_uploader("Importar estrategia (CSV)", type=["csv"], key=_strategy_uploader_key)
        if uploaded_single is None:
            st.session_state["last_import_hash"] = None
            st.session_state["import_in_progress"] = False
        else:
            data = uploaded_single.getvalue()
            filename = uploaded_single.name or ""
            h = _hash_uploaded_file(io.BytesIO(data))
            last_h = st.session_state.get("last_import_hash")
            in_progress = st.session_state.get("import_in_progress", False)
            if last_h != h or not in_progress:
                if _is_likely_marketfeeder_statement_csv(data):
                    st.session_state["import_feedback"] = "Arquivo parece statement MarketFeeder. Use o uploader de statement."
                elif _is_likely_statement_csv(data):
                    st.session_state["import_feedback"] = "Arquivo parece statement; use apenas CSV de estrategia."
                else:
                    strategies = parse_strategies_csv(io.BytesIO(data))
                    if strategies:
                        for d in strategies:
                            d["import_filename"] = filename
                        st.session_state["pending_strategy_import"] = strategies if len(strategies) > 1 else strategies[0]
                        st.session_state["last_import_hash"] = h
                        st.session_state["import_in_progress"] = True
                        st.rerun()
                    else:
                        st.session_state["import_feedback"] = "Nenhuma estrategia valida no CSV."
            st.session_state["last_import_hash"] = h


def render_consolidated_import():
    """Campo de importar várias estratégias para o modo consolidado."""
    _consolidated_uploader_key = f"import_consolidated_csv_{st.session_state.get('consolidated_uploader_nonce', 0)}"
    uploaded_consolidated = st.file_uploader(
        "Importar consolidadas (CSV)", type=["csv"], key=_consolidated_uploader_key, accept_multiple_files=True
    )
    uploaded_files = uploaded_consolidated if isinstance(uploaded_consolidated, list) else ([uploaded_consolidated] if uploaded_consolidated else [])
    if uploaded_files:
        hashes = st.session_state.get("consolidated_import_hashes", set())
        any_new = False
        skipped_mf = False
        for uf in uploaded_files:
            data = uf.getvalue()
            if _is_likely_marketfeeder_statement_csv(data):
                skipped_mf = True
                continue
            h = _hash_uploaded_file(io.BytesIO(data))
            if h in hashes:
                continue
            strategies = parse_strategies_csv(io.BytesIO(data))
            if strategies:
                for d in strategies:
                    d["import_filename"] = uf.name
                st.session_state["consolidated_strategies"] = st.session_state.get("consolidated_strategies", []) + strategies
                hashes.add(h)
                any_new = True
        st.session_state["consolidated_import_hashes"] = hashes
        if skipped_mf:
            st.session_state["import_feedback"] = "Um ou mais arquivos parecem statement MarketFeeder; use o uploader de statement."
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


def render_robot_section(snapshot, csv_bytes, is_consolidated):
    """Bloco do robô: salvar a estratégia atual na pasta do robô e gerar os sinais de hoje."""
    st.divider()
    st.subheader("🤖 Automação do Robô (Entradas de Hoje)")
    st.write("Salve a estratégia que você acabou de configurar acima na pasta do robô. Toda madrugada, o robô irá gerar os sinais de HOJE automaticamente com base nessas estratégias salvas.")
    col_bot1, col_bot2 = st.columns(2)
    with col_bot1:
        if st.button("Salvar Estratégia Atual para o Robô", disabled=is_consolidated, use_container_width=True):
            from pathlib import Path
            bot_dir = Path("config/bot_strategies/horses")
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
    with col_bot2:
        if st.button("Forçar Geração de Sinais de Hoje Agora", use_container_width=True):
            import subprocess
            subprocess.run([sys.executable, "scripts/generate_daily_entries.py", "--sport", "horses"])
            st.success("Sinais gerados na pasta data/daily_tips/horses/")
    st.divider()


def render_pending_strategy_choice():
    """Quando o CSV importado tem várias estratégias: escolher qual aplicar."""
    pending_after_upload = st.session_state.get("pending_strategy_import")
    if isinstance(pending_after_upload, list) and len(pending_after_upload) > 1:
        st.caption("Varias estrategias no CSV: escolha qual aplicar.")
        options = [s.get("strategy_name") or f"Estrategia {i+1}" for i, s in enumerate(pending_after_upload)]
        sel_idx = st.selectbox("Estrategia para aplicar", range(len(options)), format_func=lambda i: options[i], key="import_strategy_select")
        if st.button("Aplicar selecionada", key="apply_import_btn"):
            st.session_state["apply_strategy_index"] = sel_idx
            st.rerun()


def render_strategy_banner(is_consolidated):
    """Aviso do modo consolidado (com a lista das estratégias) ou da estratégia aplicada."""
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
                st.caption(f"source/market/rule/provider: {gk[0]} / {gk[1]} / {gk[2]} / {gk[3]}")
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


def render_debug_info(df, source, market, rule, provider):
    """Expander de depuração do carregamento dos sinais."""
    with st.expander("Debug (carregamento de sinais)", expanded=False):
        st.write("Selecionado:", {"source": source, "market": market, "rule": rule, "provider": provider})
        st.write("df.shape:", df.shape if df is not None else 0)
        if df is not None and not df.empty:
            st.write("df.columns(sample):", list(df.columns)[:80])


def render_statement_section():
    """Resumo e tabela do extrato importado da MarketFeeder."""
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
        disp_cols = ["placed_dt", "track_clean", "off_time", "grade_distance", "selection_trap", "selection_name", "stake", "price", "profit", "trigger"]
        avail = [c for c in disp_cols if c in mf_bets.columns]
        st.dataframe(mf_bets[avail].rename(columns={"track_clean": "track"}), use_container_width=True)
    if not mf_pl.empty:
        with st.expander("Market P/L (statement)", expanded=False):
            st.dataframe(mf_pl, use_container_width=True)
    st.checkbox(
        "Exibir tabela interna (sinais)",
        key="show_internal_signals_table",
        help="Quando ativo, exibe a tabela de resultados gerada a partir do dataset de sinais.",
    )
    if st.button("Limpar statement", key="clear_mf_statement_btn"):
        st.session_state["mf_bets_df"] = pd.DataFrame()
        st.session_state["mf_market_pl_df"] = pd.DataFrame()
        st.session_state["mf_commission_total"] = 0.0
        st.session_state["mf_loaded"] = False
        st.session_state["last_mf_statement_hash"] = None
        st.rerun()


def render_enrichment_check(df):
    """Linha de depuração: quanto falta de categoria, horário e número de corredores nos sinais."""
    def _pct_empty(ser: pd.Series) -> float:
        if ser is None or ser.empty:
            return 0.0
        if pd.api.types.is_datetime64_any_dtype(ser):
            return float(ser.isna().mean() * 100.0)
        s = ser.astype(str).str.strip()
        return float(((s == "") | s.isna()).mean() * 100.0)
    cat_pct = _pct_empty(df["category"]) if "category" in df.columns else float("nan")
    race_ts_pct = _pct_empty(df["race_ts"]) if "race_ts" in df.columns else float("nan")
    nr_pct = float(df["num_runners"].isna().mean() * 100.0) if "num_runners" in df.columns else float("nan")
    enriched_prebuilt = st.session_state.get("_enriched_prebuilt", False)
    enriched_source = "enriched prebuilt" if enriched_prebuilt else "enriched runtime"
    st.caption(
        f"[debug] Carregado: {enriched_source} | category vazio: {cat_pct:.1f}% | race_ts NaT: {race_ts_pct:.1f}% | num_runners vazio: {nr_pct:.1f}%"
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


def render_result_blocks(filt, entry_type, x_axis_mode):
    """Blocos de resultado (BACK e LAY, ou só o tipo escolhido)."""
    if entry_type == "both":
        render_block(
            "Resultados BACK",
            filt[filt["entry_type"] == "back"] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            "back",
            x_axis_mode=x_axis_mode,
        )
        render_block(
            "Resultados LAY",
            filt[filt["entry_type"] == "lay"] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            "lay",
            x_axis_mode=x_axis_mode,
        )
    else:
        render_block(
            f"Resultados {entry_type.upper()}",
            filt[filt["entry_type"] == entry_type] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            entry_type,
            x_axis_mode=x_axis_mode,
        )


def render_breakdown_charts(filt, entry_type, x_axis_mode):
    """Gráficos pequenos e cruzamentos: número de corredores por categoria e por pista."""
    if entry_type == "both":
        _render_small_charts(
            filt[filt["entry_type"] == "back"] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            "back",
            x_axis_mode=x_axis_mode,
        )
        _render_cross_nr_category(
            filt[filt["entry_type"] == "back"] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            "back",
            x_axis_mode=x_axis_mode,
        )
        _render_cross_nr_track(
            filt[filt["entry_type"] == "back"] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            "back",
            x_axis_mode=x_axis_mode,
        )
        _render_small_charts(
            filt[filt["entry_type"] == "lay"] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            "lay",
            x_axis_mode=x_axis_mode,
        )
        _render_cross_nr_category(
            filt[filt["entry_type"] == "lay"] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            "lay",
            x_axis_mode=x_axis_mode,
        )
        _render_cross_nr_track(
            filt[filt["entry_type"] == "lay"] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            "lay",
            x_axis_mode=x_axis_mode,
        )
    else:
        _render_small_charts(
            filt[filt["entry_type"] == entry_type] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            entry_type,
            x_axis_mode=x_axis_mode,
        )
        _render_cross_nr_category(
            filt[filt["entry_type"] == entry_type] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            entry_type,
            x_axis_mode=x_axis_mode,
        )
        _render_cross_nr_track(
            filt[filt["entry_type"] == entry_type] if not filt.empty and "entry_type" in filt.columns else pd.DataFrame(),
            entry_type,
            x_axis_mode=x_axis_mode,
        )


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
