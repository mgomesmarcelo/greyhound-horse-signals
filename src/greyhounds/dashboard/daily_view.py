"""Tela de acompanhamento das entradas do dia (dicas geradas para o robô)."""

import datetime
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[3]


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
