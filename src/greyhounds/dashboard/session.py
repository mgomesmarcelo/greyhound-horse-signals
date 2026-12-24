"""Estado da sessão: valores iniciais e ações pendentes, aplicadas antes de qualquer widget."""

import pandas as pd
import streamlit as st

from src.greyhounds.dashboard.filters import _rule_label_to_slug
from src.greyhounds.dashboard.strategies import (
    CORE_STATE_KEYS,
    RULE_EXTRA_KEYS,
    _apply_strategy_to_state,
)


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
