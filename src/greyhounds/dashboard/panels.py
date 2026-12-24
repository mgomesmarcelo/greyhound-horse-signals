"""Painéis da tela: bloco de resultados, tabela mensal e campo do valor base."""

import calendar
from typing import Callable, Optional

import pandas as pd
import streamlit as st
import altair as alt

from src.core.units import get_scale, get_col
from src.greyhounds.dashboard.data import _RACE_TIME_ISO_FORMAT
from src.greyhounds.dashboard.metrics import _compute_summary_metrics
from src.greyhounds.dashboard.charts import (
    SMALL_CHART_HEIGHT,
    SMALL_CHART_WIDTH,
    _render_bsp_range_perf,
    _render_forecast_rank_perf,
    _render_hour_bucket_perf,
    _render_trap_perf,
    _render_weekday_perf,
)


def _format_month_label(ts: pd.Timestamp) -> str:
    """Retorna rótulo no formato Jan/2024 (abreviação em inglês)."""
    if pd.isna(ts):
        return ""
    month_abbr = calendar.month_abbr[ts.month] if ts.month in range(1, 13) else ""
    return f"{month_abbr}/{ts.year}"


def _render_base_amount_input() -> float:
    """Campo único para definir unidades por aposta (% da banca)."""
    if "base_amount" not in st.session_state:
        st.session_state["base_amount"] = 1.00
    col_base, _ = st.columns([1, 6])
    with col_base:
        val = st.number_input(
            "Unidades por aposta (% da banca)",
            min_value=0.01,
            max_value=100000.0,
            step=0.50,
            format="%.2f",
            key="base_amount",
            label_visibility="collapsed",
            help="1 unidade = 1% da banca por aposta; 10 unidades = 10% por aposta.",
        )
        st.caption("1 unidade = 1% da banca; 10 unidades = 10%")
    return float(val)


def render_block(
    title_suffix: str,
    df_block: pd.DataFrame,
    entry_kind: str,
    extra_after_subheader: Optional[Callable[[], None]] = None,
    *,
    rule: str,
    x_axis_mode: str,
    stop_enabled: bool,
    stop_threshold: float,
    ref_factor: float,
) -> None:
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = get_scale(base_amount, ref_factor)
    summary = _compute_summary_metrics(df_block, entry_kind, base_amount, ref_factor=ref_factor)

    st.subheader(title_suffix)
    if extra_after_subheader is not None:
        extra_after_subheader()

    # Linha 1: Pistas, Sinais, Greens, Reds, Media BSP, Assertividade
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.metric("Pistas", summary["tracks"])
    with c2:
        st.metric("Sinais", summary["signals"])
    num_greens = summary["greens"]
    num_reds = summary["reds"]
    with c3:
        st.metric("Greens", num_greens)
    with c4:
        st.metric("Reds", num_reds)
    with c5:
        st.metric("Media BSP Alvo", f"{summary['avg_bsp']:.2f}")
    with c6:
        st.metric("Assertividade", f"{summary['accuracy']:.2%}")

    # Campo valor base (reutiliza ja existente)
    total_base_stake = summary["base_stake"]
    total_pnl_stake = summary["pnl_stake"]
    roi_stake = summary["roi_stake"]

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
    min_pnl = summary["min_pnl_stake"]
    with s4:
        st.metric("Menor PnL acumulado", f"{min_pnl:.2f}")
    with s5:
        st.metric("Drawdown máximo (Stake)", f"{summary['drawdown_stake']:.2f}")
    st.markdown('</div>', unsafe_allow_html=True)

    # Linha 3: Liability(10)  apenas para LAY
    if entry_kind == "lay":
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

    # Graficos de evolucao
    plot = df_block.copy()
    if not plot.empty:
        plot["ts"] = pd.to_datetime(plot["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
        plot = plot.dropna(subset=["ts"]).sort_values("ts")
        plot["_pnl_stake"] = get_col(plot, "pnl_stake_ref", "pnl_stake_fixed_10")
        plot["_pnl_liab"] = get_col(plot, "pnl_liability_ref", "pnl_liability_fixed_10")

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
                if stop_enabled and stop_threshold > 0:
                    threshold_y = -float(stop_threshold) * scale_factor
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

            if entry_kind == "lay":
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
            if entry_kind == "lay":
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
            if entry_kind == "lay":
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

    # Desempenho por dia da semana (antes da tabela)
    _render_weekday_perf(df_block, entry_kind, ref_factor=ref_factor)
    _render_trap_perf(df_block, entry_kind, ref_factor=ref_factor)
    _render_hour_bucket_perf(df_block, entry_kind, ref_factor=ref_factor)
    _render_forecast_rank_perf(df_block, entry_kind, ref_factor=ref_factor)
    _render_bsp_range_perf(df_block, entry_kind, ref_factor=ref_factor)

    # Relatorio mensal (entre desempenho semanal e tabela)
    _render_monthly_table(df_block, entry_kind, ref_factor=ref_factor)

    # Tabela
    def _pref(ref_name: str, legacy_name: str) -> str:
        return ref_name if ref_name in df_block.columns else legacy_name

    _volume_cols = [
        "total_matched_volume", "vol_top1", "vol_top2", "vol_top3",
        "second_name_by_volume", "third_name_by_volume", "pct_diff_second_vs_third",
    ]
    show_cols = [
        "date", "track_name", "category_token", "race_time_iso",
        "num_runners", "tf_top1", "tf_top2", "tf_top3",
    ]
    if rule != "forecast_odds":
        show_cols += _volume_cols
    if rule == "forecast_odds":
        show_cols += ["forecast_rank", "forecast_odds", "forecast_name_clean", "value_ratio", "value_log"]
    stake_col = _pref("stake_ref", "stake_fixed_10")
    pnl_stake_col = _pref("pnl_stake_ref", "pnl_stake_fixed_10")
    roi_stake_col = _pref("roi_row_stake_ref", "roi_row_stake_fixed_10")
    if entry_kind == "lay":
        liab_from_stake_col = _pref("liability_from_stake_ref", "liability_from_stake_fixed_10")
        stake_for_liab_col = _pref("stake_for_liability_ref", "stake_for_liability_10")
        liab_col = _pref("liability_ref", "liability_fixed_10")
        pnl_liab_col = _pref("pnl_liability_ref", "pnl_liability_fixed_10")
        roi_liab_col = _pref("roi_row_liability_ref", "roi_row_liability_fixed_10")
        roi_expo_col = _pref("roi_row_exposure_ref", "roi_row_exposure_fixed_10")
        show_cols += [
            "lay_target_name", "lay_target_bsp",
            stake_col, liab_from_stake_col,
            stake_for_liab_col, liab_col,
            "win_lose", "is_green", pnl_stake_col, pnl_liab_col,
            roi_stake_col, roi_liab_col, roi_expo_col,
        ]
    else:
        show_cols += [
            "back_target_name", "back_target_bsp",
            stake_col,
            "win_lose", "is_green", pnl_stake_col,
            roi_stake_col,
        ]
    missing = [c for c in show_cols if c not in df_block.columns]
    for c in missing:
        df_block[c] = ""
    table_label = f"Tabela {title_suffix}"
    with st.expander(table_label, expanded=False):
        if st.session_state.get("mf_loaded") and not st.session_state.get("show_internal_signals_table"):
            st.caption("Tabela interna oculta. Ative 'Exibir tabela interna (sinais)' para ver.")
        else:
            st.dataframe(df_block[show_cols], use_container_width=True)


def _render_monthly_table(df_block: pd.DataFrame, entry_kind: str, *, ref_factor: float) -> None:
    """Tabela mensal com mesmas métricas do cabeçalho."""
    base_amount = float(st.session_state.get("base_amount", 1.0))
    working = df_block.copy()
    if "race_ts" not in working.columns:
        working["race_ts"] = pd.to_datetime(working["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
    else:
        working["race_ts"] = pd.to_datetime(working["race_ts"], errors="coerce")
    working = working.dropna(subset=["race_ts"])
    if working.empty:
        st.info("Sem dados para compor o relatório mensal.")
        return

    working["month_period"] = working["race_ts"].dt.to_period("M")
    working["month_label"] = working["race_ts"].apply(_format_month_label)
    add_vr = "value_ratio" in working.columns
    add_pnl_disp = "pnl_stake_ref" in working.columns or "pnl_stake_fixed_10" in working.columns

    def _vr_stats(g: pd.DataFrame) -> dict[str, float]:
        s = pd.to_numeric(g["value_ratio"], errors="coerce")
        s = s.replace([float("inf"), float("-inf")], float("nan")).dropna()
        if s.empty:
            return {"n": 0, "mean": float("nan"), "std": float("nan"), "var": float("nan")}
        return {"n": int(len(s)), "mean": float(s.mean()), "std": float(s.std()), "var": float(s.var())}

    def _pnl_disp_stats(g: pd.DataFrame) -> dict[str, float]:
        pnl_series = get_col(g, "pnl_stake_ref", "pnl_stake_fixed_10")
        s = pd.to_numeric(pnl_series, errors="coerce")
        s = s.replace([float("inf"), float("-inf")], float("nan")).dropna()
        if s.empty:
            return {"n": 0, "mean_return": float("nan"), "std_return": float("nan"), "var": float("nan")}
        return {"n": int(len(s)), "mean_return": float(s.mean()), "std_return": float(s.std()), "var": float(s.var())}

    rows: list[dict[str, float | str]] = []
    for (period_val, label), grp in working.groupby(["month_period", "month_label"]):
        summary = _compute_summary_metrics(grp, entry_kind, base_amount, ref_factor=ref_factor)
        row: dict[str, float | str] = {
            "Mes/Ano": label,
            "_period": period_val,
            "Pistas": summary["tracks"],
            "Sinais": summary["signals"],
            "Greens": summary["greens"],
            "Reds": summary["reds"],
            "Media BSP Alvo": summary["avg_bsp"],
            "Assertividade": summary["accuracy"],
            "Base (Stake)": summary["base_stake"],
            "PnL Stake": summary["pnl_stake"],
            "ROI Stake": summary["roi_stake"],
            "Menor PnL acumulado": summary["min_pnl_stake"],
            "Drawdown máximo (Stake)": summary["drawdown_stake"],
        }
        if entry_kind == "lay":
            row.update(
                {
                    "Stake (Liability)": summary.get("stake_liab", 0.0),
                    "PnL Liability": summary.get("pnl_liab", 0.0),
                    "ROI Liability": summary.get("roi_liab", 0.0),
                    "Menor PnL (Liability)": summary.get("min_pnl_liab", 0.0),
                    "Drawdown max (Liability)": summary.get("drawdown_liab", 0.0),
                }
            )
        if add_vr:
            vr = _vr_stats(grp)
            row["VR n"] = vr["n"]
            row["VR mean"] = vr["mean"]
            row["VR std"] = vr["std"]
            row["VR var"] = vr["var"]
        if add_pnl_disp:
            pnl_d = _pnl_disp_stats(grp)
            row["Ret n"] = pnl_d["n"]
            row["Ret mean"] = pnl_d["mean_return"]
            row["Ret std"] = pnl_d["std_return"]
            row["Ret var"] = pnl_d["var"]
        rows.append(row)

    monthly_df = pd.DataFrame(rows)
    if not monthly_df.empty:
        monthly_df = monthly_df.sort_values("_period")
        # ROI mensal já presente (stake/liab). Agora adicionamos tendências.
        monthly_df["base_cum"] = monthly_df["Base (Stake)"].cumsum()
        monthly_df["pnl_cum"] = monthly_df["PnL Stake"].cumsum()
        monthly_df["ROI Stake (acum)"] = monthly_df.apply(
            lambda r: (r["pnl_cum"] / r["base_cum"]) if r["base_cum"] > 0 else 0.0,
            axis=1,
        )
        monthly_df["base_3m"] = monthly_df["Base (Stake)"].rolling(window=3, min_periods=1).sum()
        monthly_df["pnl_3m"] = monthly_df["PnL Stake"].rolling(window=3, min_periods=1).sum()
        monthly_df["ROI Stake (3M)"] = monthly_df.apply(
            lambda r: (r["pnl_3m"] / r["base_3m"]) if r["base_3m"] > 0 else 0.0,
            axis=1,
        )
        if entry_kind == "lay" and "Stake (Liability)" in monthly_df.columns:
            monthly_df["base_liab_cum"] = monthly_df["Stake (Liability)"].cumsum()
            monthly_df["pnl_liab_cum"] = monthly_df["PnL Liability"].cumsum()
            monthly_df["ROI Liability (acum)"] = monthly_df.apply(
                lambda r: (r["pnl_liab_cum"] / r["base_liab_cum"]) if r["base_liab_cum"] > 0 else 0.0,
                axis=1,
            )
            monthly_df["base_liab_3m"] = monthly_df["Stake (Liability)"].rolling(window=3, min_periods=1).sum()
            monthly_df["pnl_liab_3m"] = monthly_df["PnL Liability"].rolling(window=3, min_periods=1).sum()
            monthly_df["ROI Liability (3M)"] = monthly_df.apply(
                lambda r: (r["pnl_liab_3m"] / r["base_liab_3m"]) if r["base_liab_3m"] > 0 else 0.0,
                axis=1,
            )
        monthly_df = monthly_df.drop(columns=["_period"], errors="ignore")
        # Nomes mais claros para colunas de tendencia
        monthly_df = monthly_df.rename(columns={
            "base_cum": "Base acum.",
            "pnl_cum": "PnL acum.",
            "ROI Stake (acum)": "ROI acum.",
            "base_3m": "Base (3M)",
            "pnl_3m": "PnL (3M)",
            "ROI Stake (3M)": "ROI (3M)",
            "base_liab_cum": "Base acum. (Liab)",
            "pnl_liab_cum": "PnL acum. (Liab)",
            "ROI Liability (acum)": "ROI acum. (Liab)",
            "base_liab_3m": "Base (3M Liab)",
            "pnl_liab_3m": "PnL (3M Liab)",
            "ROI Liability (3M)": "ROI (3M Liab)",
        })
    month_order = monthly_df["Mes/Ano"].tolist() if not monthly_df.empty else []
    with st.expander(f"Relatorio mensal ({entry_kind.upper()})", expanded=False):
        _fmt_monthly = {}
        for c in monthly_df.columns:
            if c == "Mes/Ano":
                continue
            if c in ("Assertividade", "ROI Stake", "ROI acum.", "ROI (3M)") or "ROI" in c:
                _fmt_monthly[c] = "{:.2%}"
            elif c in ("Pistas", "Sinais", "Greens", "Reds") or c == "VR n" or c == "Ret n":
                _fmt_monthly[c] = "{:.0f}"
            elif c in ("VR mean", "VR std", "VR var") or c in ("Ret mean", "Ret std", "Ret var"):
                _fmt_monthly[c] = "{:.4f}"
            else:
                _fmt_monthly[c] = "{:.2f}"
        st.dataframe(monthly_df.style.format(_fmt_monthly), use_container_width=True)
        chart_data = working.copy()
        chart_data["date_only"] = chart_data["race_ts"].dt.date
        chart_data["_pnl_stake"] = get_col(chart_data, "pnl_stake_ref", "pnl_stake_fixed_10")
        daily_raw = (
            chart_data.groupby(["month_label", "month_period", "date_only"], as_index=False)[["_pnl_stake"]]
            .sum()
            .sort_values("date_only")
        )
        # Garante que cada mes apareca na janela inteira (preenche dias sem apostas com 0)
        filled_frames: list[pd.DataFrame] = []
        for (mlabel, mperiod), grp in daily_raw.groupby(["month_label", "month_period"]):
            try:
                start_date = mperiod.start_time.date()
                end_date = mperiod.end_time.date()
            except Exception:
                start_date = grp["date_only"].min()
                end_date = grp["date_only"].max()
            full_dates = pd.date_range(start_date, end_date, freq="D").date
            base = pd.DataFrame({"date_only": full_dates})
            merged = base.merge(grp[["date_only", "_pnl_stake"]], on="date_only", how="left")
            merged["month_label"] = mlabel
            merged["_pnl_stake"] = merged["_pnl_stake"].fillna(0)
            filled_frames.append(merged)
        daily = pd.concat(filled_frames, ignore_index=True) if filled_frames else pd.DataFrame()
        daily = daily[daily["month_label"].notna()]
        if daily.empty:
            st.info("Sem dados suficientes para gerar os gráficos mensais.")
        else:
            local_scale = get_scale(base_amount, ref_factor)
            daily["cum_stake"] = daily.groupby("month_label")["_pnl_stake"].cumsum() * local_scale
            month_sort = month_order or list(daily["month_label"].unique())
            col_count = min(4, max(1, len(month_sort)))
            zero_line = alt.Chart().mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
            base_line = (
                alt.Chart()
                .mark_line(color="#85b4ff")
                .encode(
                    x=alt.X("date_only:T", title="", axis=alt.Axis(format="%d/%m")),
                    y=alt.Y("cum_stake:Q", title="PnL"),
                )
                .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
            )
            month_chart = (
                alt.layer(zero_line, base_line)
                .facet(
                    facet=alt.Facet("month_label:N", sort=month_sort, title=""),
                    columns=col_count,
                    data=daily,
                )
                .resolve_scale(x="independent", y="independent")
            )
            st.markdown("**Evolução mensal (PnL acumulado por dia)**")
            st.altair_chart(month_chart.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
