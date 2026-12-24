"""Barra de botões (exportar, importar, robô) e os blocos logo abaixo dela."""

import sys
import io

import pandas as pd
import streamlit as st

from src.core.strategy_csv import _is_likely_marketfeeder_statement_csv
from src.horses.dashboard.metrics import _calc_drawdown_series
from src.horses.dashboard.strategies import (
    _build_consolidated_df_by_groups,
    _format_strategy_line,
    get_current_strategy_snapshot,
    get_group_key,
    _hash_uploaded_file,
    _is_likely_statement_csv,
    parse_strategies_csv,
    strategies_list_to_csv_bytes,
    strategy_to_csv_bytes,
    _visualize_label,
)
from src.horses.dashboard.statement import parse_marketfeeder_statement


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
