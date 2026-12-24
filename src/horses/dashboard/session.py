"""Estado da sessão: valores iniciais e ações pendentes, aplicadas antes dos seletores."""

import pandas as pd
import streamlit as st

from src.horses.dashboard.filters import _rule_label_to_slug
from src.horses.dashboard.strategies import (
    CORE_STATE_KEYS,
    RULE_EXTRA_KEYS,
    _apply_strategy_to_state,
)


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
