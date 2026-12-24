"""Painéis da tela: bloco de resultados, tabela mensal e campo do valor base."""

import calendar

import pandas as pd
import streamlit as st
import altair as alt

from src.horses.dashboard.metrics import _compute_summary_metrics
from src.horses.dashboard.charts import (
    SMALL_CHART_HEIGHT,
    SMALL_CHART_WIDTH,
    _render_forecast_rank_perf,
    _render_hour_bucket_perf,
    _render_num_runners_perf,
    _render_weekday_perf,
)


def _format_month_label(ts: pd.Timestamp) -> str:
    """Retorna rótulo no formato Jan/2024 (abreviação em inglês)."""
    if pd.isna(ts):
        return ""
    month_abbr = calendar.month_abbr[ts.month] if ts.month in range(1, 13) else ""
    return f"{month_abbr}/{ts.year}"


def _render_base_amount_input(default: float = 1.0) -> float:
    """Campo único para definir a base de Stake/Liab, usado em todos os modos."""
    if "base_amount" not in st.session_state:
        st.session_state["base_amount"] = float(default)
    col_base, _ = st.columns([1, 6])
    with col_base:
        val = st.number_input(
            "Valor base (Stake e Liability)",
            min_value=0.01,
            max_value=100000.0,
            value=float(st.session_state["base_amount"]),
            step=0.10,
            format="%.2f",
            key="base_amount",
            label_visibility="collapsed",
            help="Padrão: 1 unidade. Ajuste para reescalar PnL/ROI/drawdown.",
        )
        st.caption("Stake/Liab base (padrão: 1 unidade)")
    return float(val)


def _render_monthly_table(df_block: pd.DataFrame, entry_kind: str, base_amount: float | None = None) -> None:
    if base_amount is None:
        base_amount = float(st.session_state.get("base_amount", 1.0))
    working = df_block.copy()
    if "race_ts" in working.columns:
        working["race_ts"] = pd.to_datetime(working["race_ts"], errors="coerce")
    elif "race_time_iso" in working.columns:
        working["race_ts"] = pd.to_datetime(working["race_time_iso"], errors="coerce")
    else:
        st.info("Sem dados para compor o relatório mensal (coluna de data/hora da corrida não disponível).")
        return
    working = working.dropna(subset=["race_ts"])
    if working.empty:
        st.info("Sem dados para compor o relatório mensal.")
        return

    working["month_period"] = working["race_ts"].dt.to_period("M")
    working["month_label"] = working["race_ts"].apply(_format_month_label)
    rows: list[dict[str, float | str]] = []
    for (period_val, label), grp in working.groupby(["month_period", "month_label"]):
        summary = _compute_summary_metrics(grp, entry_kind, base_amount)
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
        rows.append(row)

    monthly_df = pd.DataFrame(rows)
    month_order: list[str] = []
    if not monthly_df.empty:
        monthly_df = monthly_df.sort_values("_period").drop(columns=["_period"], errors="ignore")
        month_order = monthly_df["Mes/Ano"].tolist()
    with st.expander(f"Relatorio mensal ({entry_kind.upper()})", expanded=False):
        st.dataframe(monthly_df, use_container_width=True)
        if not working.empty and "pnl_stake_fixed_10" in working.columns:
            chart_data = working.copy()
            chart_data["date_only"] = chart_data["race_ts"].dt.date
            chart_data["_pnl_stake"] = pd.to_numeric(chart_data["pnl_stake_fixed_10"], errors="coerce").fillna(0.0)
            daily_raw = (
                chart_data.groupby(["month_label", "month_period", "date_only"], as_index=False)[["_pnl_stake"]]
                .sum()
                .sort_values("date_only")
            )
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
            if not daily.empty:
                local_scale = base_amount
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
                st.markdown("**Evolucao mensal (PnL acumulado por dia)**")
                st.altair_chart(month_chart.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)


def render_block(
    title_suffix: str,
    df_block: pd.DataFrame,
    entry_kind: str,
    *,
    x_axis_mode: str,
) -> None:
    # Evita SettingWithCopy em atribuicoes posteriores
    df_block = df_block.copy()
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = base_amount
    summary = _compute_summary_metrics(df_block, entry_kind, base_amount)

    st.subheader(title_suffix)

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

    total_base_stake = summary["base_stake"]
    total_pnl_stake = summary["pnl_stake"]
    roi_stake = summary["roi_stake"]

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

    plot = df_block.copy()
    if not plot.empty and "race_time_iso" in plot.columns:
        plot["ts"] = pd.to_datetime(plot["race_time_iso"], errors="coerce")
        plot = plot.dropna(subset=["ts"]).sort_values("ts")

        if x_axis_mode == "Dia":
            plot["date_only"] = plot["ts"].dt.date
            daily = (
                plot.groupby("date_only", as_index=False)[["pnl_stake_fixed_10", "pnl_liability_fixed_10"]]
                .sum()
                .sort_values("date_only")
            )
            daily["cum_stake"] = (daily["pnl_stake_fixed_10"] * scale_factor).cumsum()
            daily["cum_liab"] = (daily["pnl_liability_fixed_10"] * scale_factor).cumsum()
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
            plot_intraday = plot.sort_values("ts").copy()
            plot_intraday["date_only"] = plot_intraday["ts"].dt.date
            plot_intraday["_pnl_stake_scaled"] = plot_intraday["pnl_stake_fixed_10"] * scale_factor
            plot_intraday["intraday_cum_stake"] = plot_intraday.groupby("date_only")["_pnl_stake_scaled"].cumsum()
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
            with st.expander("Drawdown Stake por dia (minimo intradiario)", expanded=False):
                zero_line_dd = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
                min_line = alt.Chart(stake_dd).mark_line().encode(
                    x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                    y=alt.Y("min_intraday_stake:Q", title="Pior nivel intradiario do dia"),
                )
                close_line = alt.Chart(stake_dd).mark_line().encode(
                    x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                    y=alt.Y("close_stake:Q"),
                    color=alt.value("#06D6A0"),
                )
                st.altair_chart(alt.layer(zero_line_dd, min_line, close_line).configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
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
                plot_intraday["_pnl_liab_scaled"] = plot_intraday["pnl_liability_fixed_10"] * scale_factor
                plot_intraday["intraday_cum_liab"] = plot_intraday.groupby("date_only")["_pnl_liab_scaled"].cumsum()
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
                with st.expander("Drawdown Liability por dia (minimo intradiario)", expanded=False):
                    zero_line_dd2 = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
                    min_line_liab = alt.Chart(liab_dd).mark_line().encode(
                        x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                        y=alt.Y("min_intraday_liab:Q", title="Pior nivel intradiario do dia"),
                    )
                    close_line_liab = alt.Chart(liab_dd).mark_line().encode(
                        x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                        y=alt.Y("close_liab:Q"),
                        color=alt.value("#FDE74C"),
                    )
                    st.altair_chart(alt.layer(zero_line_dd2, min_line_liab, close_line_liab).configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
        else:
            plot["bet_idx"] = range(1, len(plot) + 1)
            plot["cum_stake"] = (plot["pnl_stake_fixed_10"] * scale_factor).cumsum()
            if entry_kind == "lay":
                plot["cum_liab"] = (plot["pnl_liability_fixed_10"] * scale_factor).cumsum()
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

    _render_weekday_perf(df_block, entry_kind)
    _render_hour_bucket_perf(df_block, entry_kind)
    _render_num_runners_perf(df_block, entry_kind)
    _render_forecast_rank_perf(df_block, entry_kind)
    _render_monthly_table(df_block, entry_kind, base_amount)

    show_cols = [
        "date",
        "track_name",
        "category_token",
        "race_time_iso",
        "num_runners",
        "total_matched_volume",
        "tf_top1",
        "tf_top2",
        "tf_top3",
        "vol_top1",
        "vol_top2",
        "vol_top3",
        "second_name_by_volume",
        "third_name_by_volume",
        "pct_diff_second_vs_third",
    ]
    if entry_kind == "lay":
        show_cols += [
            "lay_target_name",
            "lay_target_bsp",
            "stake_fixed_10",
            "liability_from_stake_fixed_10",
            "stake_for_liability_10",
            "liability_fixed_10",
            "win_lose",
            "is_green",
            "pnl_stake_fixed_10",
            "pnl_liability_fixed_10",
            "roi_row_stake_fixed_10",
            "roi_row_liability_fixed_10",
        ]
    else:
        show_cols += [
            "back_target_name",
            "back_target_bsp",
            "stake_fixed_10",
            "win_lose",
            "is_green",
            "pnl_stake_fixed_10",
            "roi_row_stake_fixed_10",
        ]
    missing = [c for c in show_cols if c not in df_block.columns]
    for c in missing:
        df_block[c] = ""
    table_label = f"Tabela {title_suffix}"
    with st.expander(table_label, expanded=False):
        st.dataframe(df_block[show_cols], use_container_width=True)
