"""Resultados: dispersão, resumo, gráficos de evolução, tabela e gráficos por recorte."""

import pandas as pd
import streamlit as st
import altair as alt

from src.core.units import get_scale, get_col
from src.greyhounds.dashboard.data import _RACE_TIME_ISO_FORMAT
from src.greyhounds.dashboard.metrics import _compute_summary_metrics
from src.greyhounds.dashboard.charts import (
    _render_cross_nr_category,
    _render_cross_nr_track,
    _render_small_charts,
)
from src.greyhounds.dashboard.panels import render_block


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
