"""Gráficos de desempenho: dia da semana, trap, horário, posição no forecast, faixa de BSP, categoria e pista."""

import re

import pandas as pd
import streamlit as st
import altair as alt

from src.core.units import get_scale, get_col
from src.greyhounds.dashboard.data import _RACE_TIME_ISO_FORMAT


# Tamanho padrão dos gráficos pequenos dos painéis de desempenho.
SMALL_CHART_WIDTH = 360
SMALL_CHART_HEIGHT = 180


def _render_weekday_perf(df_block: pd.DataFrame, entry_kind: str, *, ref_factor: float) -> None:
    """Barra por dia da semana com linha zero."""
    if df_block.empty or "race_time_iso" not in df_block.columns:
        return
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = get_scale(base_amount, ref_factor)
    plot = df_block.copy()
    plot["ts"] = pd.to_datetime(plot["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
    plot = plot.dropna(subset=["ts"]).sort_values("ts")
    if plot.empty:
        return
    plot["_pnl_stake"] = get_col(plot, "pnl_stake_ref", "pnl_stake_fixed_10")
    plot["_pnl_liab"] = get_col(plot, "pnl_liability_ref", "pnl_liability_fixed_10")
    plot["date_only"] = plot["ts"].dt.date
    daily = (
        plot.groupby("date_only", as_index=False)[["_pnl_stake", "_pnl_liab"]]
        .sum()
        .sort_values("date_only")
    )
    daily["weekday"] = pd.to_datetime(daily["date_only"]).dt.weekday
    wd_order = [0, 1, 2, 3, 4, 5, 6]
    wd_names = {0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sab", 6: "Dom"}
    wd_order_names = [wd_names[w] for w in wd_order]
    by_wd = daily.groupby("weekday", as_index=False)[["_pnl_stake", "_pnl_liab"]].sum()
    by_wd["weekday_name"] = by_wd["weekday"].map(wd_names)
    by_wd["weekday_name"] = pd.Categorical(by_wd["weekday_name"], categories=wd_order_names, ordered=True)
    by_wd["pnl_stake"] = by_wd["_pnl_stake"] * scale_factor
    if entry_kind == "lay":
        by_wd["pnl_liab"] = by_wd["_pnl_liab"] * scale_factor

    zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
    bar_stake = (
        alt.Chart(by_wd)
        .mark_bar()
        .encode(
            x=alt.X("weekday_name:N", sort=wd_order_names, title=""),
            y=alt.Y("pnl_stake:Q", title="PnL"),
        )
        .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
    )
    stake_chart = alt.layer(zero_line, bar_stake)
    with st.expander("Desempenho por dia da semana (PnL agregado)", expanded=False):
        if entry_kind == "lay":
            zero_line_liab = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
            bar_liab = (
                alt.Chart(by_wd)
                .mark_bar(color="#8888FF")
                .encode(
                    x=alt.X("weekday_name:N", sort=wd_order_names, title=""),
                    y=alt.Y("pnl_liab:Q", title="PnL"),
                )
                .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
            )
            liab_chart = alt.layer(zero_line_liab, bar_liab)
            st.altair_chart(
                alt.vconcat(
                    stake_chart.properties(title="Stake"),
                    liab_chart.properties(title="Liability"),
                ).resolve_scale(y="independent").configure_view(stroke="#888", strokeWidth=1),
                use_container_width=True,
            )
        else:
            st.altair_chart(
                stake_chart.configure_view(stroke="#888", strokeWidth=1).properties(title="Stake"),
                use_container_width=True,
            )


def _render_trap_perf(df_block: pd.DataFrame, entry_kind: str, *, ref_factor: float) -> None:
    """Barra por trap com mesma lógica do gráfico semanal."""
    if df_block.empty or "trap_number" not in df_block.columns:
        return
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = get_scale(base_amount, ref_factor)
    plot = df_block.copy()
    plot["trap_number"] = pd.to_numeric(plot["trap_number"], errors="coerce").astype("Int64")
    plot = plot.dropna(subset=["trap_number"])
    if plot.empty:
        return
    plot["_pnl_stake"] = get_col(plot, "pnl_stake_ref", "pnl_stake_fixed_10")
    plot["_pnl_liab"] = get_col(plot, "pnl_liability_ref", "pnl_liability_fixed_10")
    by_trap = plot.groupby("trap_number", as_index=False)[["_pnl_stake", "_pnl_liab"]].sum()
    max_trap_in_data = by_trap["trap_number"].max() if not by_trap.empty else 6
    max_limit = 10 if max_trap_in_data and max_trap_in_data > 6 else 6
    order_labels = [str(i) for i in range(1, max_limit + 1)]
    by_trap["trap_label"] = by_trap["trap_number"].astype(int).astype(str)
    by_trap = by_trap[by_trap["trap_label"].isin(order_labels)]
    if by_trap.empty:
        return
    by_trap["trap_label"] = pd.Categorical(by_trap["trap_label"], categories=order_labels, ordered=True)
    by_trap["pnl_stake"] = by_trap["_pnl_stake"] * scale_factor
    if entry_kind == "lay":
        by_trap["pnl_liab"] = by_trap["_pnl_liab"] * scale_factor

    zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
    bar_stake = (
        alt.Chart(by_trap)
        .mark_bar()
        .encode(
            x=alt.X("trap_label:N", sort=order_labels, title=""),
            y=alt.Y("pnl_stake:Q", title="PnL"),
        )
        .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
    )
    stake_chart = alt.layer(zero_line, bar_stake)
    with st.expander("Desempenho por trap (PnL agregado)", expanded=False):
        if entry_kind == "lay":
            zero_line_liab = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
            bar_liab = (
                alt.Chart(by_trap)
                .mark_bar(color="#8888FF")
                .encode(
                    x=alt.X("trap_label:N", sort=order_labels, title=""),
                    y=alt.Y("pnl_liab:Q", title="PnL"),
                )
                .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
            )
            liab_chart = alt.layer(zero_line_liab, bar_liab)
            st.altair_chart(
                alt.vconcat(
                    stake_chart.properties(title="Stake"),
                    liab_chart.properties(title="Liability"),
                ).resolve_scale(y="independent").configure_view(stroke="#888", strokeWidth=1),
                use_container_width=True,
            )
        else:
            st.altair_chart(
                stake_chart.configure_view(stroke="#888", strokeWidth=1).properties(title="Stake"),
                use_container_width=True,
            )


def _render_hour_bucket_perf(df_block: pd.DataFrame, entry_kind: str, *, ref_factor: float) -> None:
    """Barra por faixa de horario (mesmos buckets do filtro)."""
    if df_block.empty or "race_time_iso" not in df_block.columns:
        return
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = get_scale(base_amount, ref_factor)
    plot = df_block.copy()

    def _bucket(series: pd.Series) -> pd.Series:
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

    bucket_order = ["00:00-03:59", "04:00-07:59", "08:00-12:00", "12:01-16:00", "16:01-20:00", "20:01-23:59"]
    plot["hour_bucket"] = _bucket(plot["race_time_iso"])
    plot = plot.dropna(subset=["hour_bucket"])
    if plot.empty:
        return
    plot["_pnl_stake"] = get_col(plot, "pnl_stake_ref", "pnl_stake_fixed_10")
    plot["_pnl_liab"] = get_col(plot, "pnl_liability_ref", "pnl_liability_fixed_10")
    by_bucket = plot.groupby("hour_bucket", as_index=False)[["_pnl_stake", "_pnl_liab"]].sum()
    by_bucket = by_bucket[by_bucket["hour_bucket"].isin(bucket_order)]
    if by_bucket.empty:
        return
    by_bucket["hour_bucket"] = pd.Categorical(by_bucket["hour_bucket"], categories=bucket_order, ordered=True)
    by_bucket = by_bucket.sort_values("hour_bucket")
    by_bucket["pnl_stake"] = by_bucket["_pnl_stake"] * scale_factor
    if entry_kind == "lay":
        by_bucket["pnl_liab"] = by_bucket["_pnl_liab"] * scale_factor

    zero_line = (
        alt.Chart(pd.DataFrame({"y": [0]}))
        .mark_rule(color="red", strokeWidth=1)
        .encode(y="y:Q")
    )
    bar_stake = (
        alt.Chart(by_bucket)
        .mark_bar()
        .encode(
            x=alt.X(
                "hour_bucket:N",
                sort=bucket_order,
                title="",
            ),
            y=alt.Y("pnl_stake:Q", title="PnL"),
        )
        .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
    )
    stake_chart = alt.layer(zero_line, bar_stake)
    with st.expander("Desempenho por faixa horária (PnL agregado)", expanded=False):
        if entry_kind == "lay":
            zero_line_liab = (
                alt.Chart(pd.DataFrame({"y": [0]}))
                .mark_rule(color="red", strokeWidth=1)
                .encode(y="y:Q")
            )
            bar_liab = (
                alt.Chart(by_bucket)
                .mark_bar(color="#8888FF")
                .encode(
                    x=alt.X(
                        "hour_bucket:N",
                        sort=bucket_order,
                        title="",
                    ),
                    y=alt.Y("pnl_liab:Q", title="PnL"),
                )
                .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
            )
            liab_chart = alt.layer(zero_line_liab, bar_liab)

            chart = alt.vconcat(
                stake_chart.properties(title="Stake"),
                liab_chart.properties(title="Liability"),
            ).resolve_scale(y="independent").configure_view(stroke="#888", strokeWidth=1)
        else:
            chart = stake_chart.configure_view(stroke="#888", strokeWidth=1).properties(title="Stake")

        st.altair_chart(chart, use_container_width=True)


def _render_forecast_rank_perf(df_block: pd.DataFrame, entry_kind: str, *, ref_factor: float) -> None:
    """Barra por forecast_rank (so aparece quando a regra e forecast_odds e ha coluna forecast_rank)."""
    if df_block.empty or "forecast_rank" not in df_block.columns:
        return
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = get_scale(base_amount, ref_factor)
    plot = df_block.copy()
    plot["forecast_rank"] = pd.to_numeric(plot["forecast_rank"], errors="coerce")
    plot = plot.dropna(subset=["forecast_rank"])
    if plot.empty:
        return
    plot["_pnl_stake"] = get_col(plot, "pnl_stake_ref", "pnl_stake_fixed_10")
    plot["_pnl_liab"] = get_col(plot, "pnl_liability_ref", "pnl_liability_fixed_10")
    by_rank = plot.groupby("forecast_rank", as_index=False)[["_pnl_stake", "_pnl_liab"]].sum()
    by_rank["forecast_rank"] = by_rank["forecast_rank"].astype(int)
    by_rank["rank_label"] = by_rank["forecast_rank"].astype(str)
    order_labels = sorted(by_rank["rank_label"].unique(), key=lambda x: int(x))
    if not order_labels:
        return
    by_rank["rank_label"] = pd.Categorical(by_rank["rank_label"], categories=order_labels, ordered=True)
    by_rank["pnl_stake"] = by_rank["_pnl_stake"] * scale_factor
    if entry_kind == "lay":
        by_rank["pnl_liab"] = by_rank["_pnl_liab"] * scale_factor

    zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
    bar_stake = (
        alt.Chart(by_rank)
        .mark_bar()
        .encode(
            x=alt.X("rank_label:N", sort=order_labels, title=""),
            y=alt.Y("pnl_stake:Q", title="PnL"),
        )
        .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
    )
    stake_chart = alt.layer(zero_line, bar_stake)
    with st.expander("Desempenho por forecast rank (PnL agregado)", expanded=False):
        if entry_kind == "lay":
            zero_line_liab = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
            bar_liab = (
                alt.Chart(by_rank)
                .mark_bar(color="#8888FF")
                .encode(
                    x=alt.X("rank_label:N", sort=order_labels, title=""),
                    y=alt.Y("pnl_liab:Q", title="PnL"),
                )
                .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
            )
            liab_chart = alt.layer(zero_line_liab, bar_liab)
            st.altair_chart(
                alt.vconcat(
                    stake_chart.properties(title="Stake"),
                    liab_chart.properties(title="Liability"),
                ).resolve_scale(y="independent").configure_view(stroke="#888", strokeWidth=1),
                use_container_width=True,
            )
        else:
            st.altair_chart(
                stake_chart.configure_view(stroke="#888", strokeWidth=1).properties(title="Stake"),
                use_container_width=True,
            )


def _render_bsp_range_perf(df_block: pd.DataFrame, entry_kind: str, *, ref_factor: float) -> None:
    """Barra por faixa de BSP com mesma logica dos demais graficos de desempenho."""
    bsp_col = "lay_target_bsp" if entry_kind == "lay" else "back_target_bsp"
    if entry_kind not in ("back", "lay"):
        bsp_col = "back_target_bsp"
    if df_block.empty or bsp_col not in df_block.columns:
        return
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = get_scale(base_amount, ref_factor)
    plot = df_block.copy()
    plot["_bsp"] = pd.to_numeric(plot[bsp_col], errors="coerce")
    plot = plot.dropna(subset=["_bsp"])
    if plot.empty:
        return

    bins = [0, 2.00, 4.00, 6.00, 10.00, 15.00, 20.00, 30.00, 50.00, float("inf")]
    labels = ["1.01-2.00", "2.01-4.00", "4.01-6.00", "6.01-10.00", "10.01-15.00", "15.01-20.00", "20.01-30.00", "30.01-50.00", "50.01+"]
    plot["bsp_range"] = pd.cut(plot["_bsp"], bins=bins, labels=labels, right=True)
    plot = plot.dropna(subset=["bsp_range"])
    if plot.empty:
        return

    plot["_pnl_stake"] = get_col(plot, "pnl_stake_ref", "pnl_stake_fixed_10")
    plot["_pnl_liab"] = get_col(plot, "pnl_liability_ref", "pnl_liability_fixed_10")
    by_range = plot.groupby("bsp_range", as_index=False, observed=True)[["_pnl_stake", "_pnl_liab"]].sum()
    if by_range.empty:
        return
    by_range["bsp_range"] = pd.Categorical(by_range["bsp_range"], categories=labels, ordered=True)
    by_range = by_range.sort_values("bsp_range")
    by_range["pnl_stake"] = by_range["_pnl_stake"] * scale_factor
    if entry_kind == "lay":
        by_range["pnl_liab"] = by_range["_pnl_liab"] * scale_factor

    zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
    bar_stake = (
        alt.Chart(by_range)
        .mark_bar()
        .encode(
            x=alt.X("bsp_range:N", sort=labels, title=""),
            y=alt.Y("pnl_stake:Q", title="PnL"),
        )
        .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
    )
    stake_chart = alt.layer(zero_line, bar_stake)
    with st.expander("Desempenho por faixa de BSP (PnL agregado)", expanded=False):
        if entry_kind == "lay":
            zero_line_liab = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
            bar_liab = (
                alt.Chart(by_range)
                .mark_bar(color="#8888FF")
                .encode(
                    x=alt.X("bsp_range:N", sort=labels, title=""),
                    y=alt.Y("pnl_liab:Q", title="PnL"),
                )
                .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
            )
            liab_chart = alt.layer(zero_line_liab, bar_liab)
            st.altair_chart(
                alt.vconcat(
                    stake_chart.properties(title="Stake"),
                    liab_chart.properties(title="Liability"),
                ).resolve_scale(y="independent").configure_view(stroke="#888", strokeWidth=1),
                use_container_width=True,
            )
        else:
            st.altair_chart(
                stake_chart.configure_view(stroke="#888", strokeWidth=1).properties(title="Stake"),
                use_container_width=True,
            )


# Graficos pequenos: evolucao por pista e por categoria (um bloco por tipo de entrada)
def _render_small_charts(df_block: pd.DataFrame, entry_kind: str, *, x_axis_mode: str, ref_factor: float) -> None:
    plot2 = df_block.copy()
    if plot2.empty:
        return
    plot2["ts"] = pd.to_datetime(plot2["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
    plot2 = plot2.dropna(subset=["ts"]).sort_values("ts")
    plot2["date_only"] = plot2["ts"].dt.date
    local_scale = get_scale(float(st.session_state.get("base_amount", 1.0)), ref_factor)
    plot2["_pnl_stake"] = get_col(plot2, "pnl_stake_ref", "pnl_stake_fixed_10")
    pnl_stake_col = "_pnl_stake"

    # Por pista
    if x_axis_mode == "Dia":
        td = plot2.groupby(["track_name", "date_only"], as_index=False)[["_pnl_stake"]].sum().sort_values("date_only")
        if not td.empty:
            td["cum"] = td.groupby("track_name")["_pnl_stake"].cumsum() * local_scale
            track_counts = plot2.groupby("track_name", as_index=False).size().rename(columns={"size": "count"})
            td = td.merge(track_counts, on="track_name", how="left")
            td["count"] = td["count"].fillna(0).astype(int)
            td["track_title"] = td["track_name"].astype(str) + " (" + td["count"].astype(str) + ")"
            st.subheader(f"Evolucao por pista (PnL acumulado) - {entry_kind.upper()}")
            base_tracks = (
                alt.Chart(td)
                .mark_line()
                .encode(
                    x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                    y=alt.Y("cum:Q", title="PnL"),
                )
                .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
            )
            zero_line_t = alt.Chart(td).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
            chart_tracks = alt.layer(zero_line_t, base_tracks).facet(facet="track_title:N", columns=4)
            st.altair_chart(chart_tracks.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
    else:
        # Evolucao por sequencia de apostas dentro de cada pista
        plot2["bet_idx"] = plot2.groupby("track_name").cumcount() + 1
        plot2["cum"] = plot2.groupby("track_name")["_pnl_stake"].cumsum() * local_scale
        td = plot2[["track_name", "bet_idx", "cum"]].copy()
        if not td.empty:
            track_counts = plot2.groupby("track_name", as_index=False).size().rename(columns={"size": "count"})
            td = td.merge(track_counts, on="track_name", how="left")
            td["count"] = td["count"].fillna(0).astype(int)
            td["track_title"] = td["track_name"].astype(str) + " (" + td["count"].astype(str) + ")"
            st.subheader(f"Evolucao por pista (PnL acumulado) - {entry_kind.upper()}")
            base_tracks = (
                alt.Chart(td)
                .mark_line()
                .encode(
                    x=alt.X("bet_idx:Q", title="Bet #"),
                    y=alt.Y("cum:Q", title="PnL"),
                )
                .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
            )
            zero_line_t = alt.Chart(td).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
            chart_tracks = alt.layer(zero_line_t, base_tracks).facet(facet="track_title:N", columns=4)
            st.altair_chart(chart_tracks.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)

    # Por categoria (apenas letras A/B/D/OR/IV...) sem subcategorias)
    if "category" in plot2.columns:
        cd = plot2[plot2["category"].astype(str).str.len() > 0].copy()
        if not cd.empty:
            cat_counts = cd.groupby("category", as_index=False).size().rename(columns={"size": "count"})
            if x_axis_mode == "Dia":
                cd = cd.groupby(["category", "date_only"], as_index=False)[["_pnl_stake"]].sum().sort_values("date_only")
                cd = cd.merge(cat_counts, on="category", how="left")
                cd["count"] = cd["count"].fillna(0).astype(int)
                cd["cum"] = cd.groupby("category")["_pnl_stake"].cumsum() * local_scale
                cd["category_title"] = cd["category"].astype(str) + " (" + cd["count"].astype(str) + ")"
                st.subheader(f"Evolucao por categoria (PnL acumulado) - {entry_kind.upper()}")
                base_cats = (
                    alt.Chart(cd)
                    .mark_line()
                    .encode(
                        x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                        y=alt.Y("cum:Q", title="PnL"),
                    )
                    .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
                )
                zero_line_c = alt.Chart(cd).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
                chart_cats = alt.layer(zero_line_c, base_cats).facet(facet="category_title:N", columns=4)
                st.altair_chart(chart_cats.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
            else:
                # Evolucao por sequencia de apostas dentro de cada categoria
                cd["bet_idx"] = cd.groupby("category").cumcount() + 1
                cd["cum"] = cd.groupby("category")["_pnl_stake"].cumsum() * local_scale
                cd = cd.merge(cat_counts, on="category", how="left")
                cd["count"] = cd["count"].fillna(0).astype(int)
                cd["category_title"] = cd["category"].astype(str) + " (" + cd["count"].astype(str) + ")"
                st.subheader(f"Evolucao por categoria (PnL acumulado) - {entry_kind.upper()}")
                base_cats = (
                    alt.Chart(cd)
                    .mark_line()
                    .encode(
                        x=alt.X("bet_idx:Q", title="Bet #"),
                        y=alt.Y("cum:Q", title="PnL"),
                    )
                    .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
                )
                zero_line_c = alt.Chart(cd).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
                chart_cats = alt.layer(zero_line_c, base_cats).facet(facet="category_title:N", columns=4)
                st.altair_chart(chart_cats.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)

    # Por subcategoria (tokens completos A1/A2/D1/OR3/...)
    if "category_token" in plot2.columns:
        sd = plot2[plot2["category_token"].astype(str).str.len() > 0].copy()
        if not sd.empty:
            sub_counts = sd.groupby("category_token", as_index=False).size().rename(columns={"size": "count"})
            # Ordenacao numerica de subcategorias (A1, A2, ..., A10)
            def _subkey(x: str) -> tuple[str, int]:
                m = re.match(r"^([A-Z]+)(\d+)$", str(x))
                if m:
                    return (m.group(1), int(m.group(2)))
                m2 = re.match(r"^([A-Z]+)", str(x))
                return ((m2.group(1) if m2 else str(x)), 0)
            ordered_tokens = sorted(sub_counts["category_token"].astype(str).unique().tolist(), key=_subkey)
            if x_axis_mode == "Dia":
                sd = sd.groupby(["category_token", "date_only"], as_index=False)[[pnl_stake_col]].sum().sort_values("date_only")
                sd = sd.merge(sub_counts, on="category_token", how="left")
                sd["count"] = sd["count"].fillna(0).astype(int)
                sd["cum"] = sd.groupby("category_token")[pnl_stake_col].cumsum() * local_scale
                sd["subcat_title"] = sd["category_token"].astype(str) + " (" + sd["count"].astype(str) + ")"
                sd["category_token"] = pd.Categorical(sd["category_token"], categories=ordered_tokens, ordered=True)
                st.subheader(f"Evolucao por subcategoria (PnL acumulado) - {entry_kind.upper()}")
                base_sub = (
                    alt.Chart(sd)
                    .mark_line()
                    .encode(
                        x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                        y=alt.Y("cum:Q", title="PnL"),
                    )
                    .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
                )
                zero_line_s = alt.Chart(sd).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
                # label com contagem
                count_text_s = (
                    alt.Chart(sd)
                    .mark_text(align="left", baseline="top", dx=4, dy=4, color="#AAAAAA", fontSize=10)
                    .encode(text=alt.Text("count:Q", format=".0f"))
                )
                chart_sub = alt.layer(zero_line_s, base_sub, count_text_s).facet(
                    facet=alt.Facet("category_token:N", sort=ordered_tokens, header=alt.Header(title="subcat_title")),
                    columns=4,
                )
                st.altair_chart(chart_sub.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
            else:
                sd["bet_idx"] = sd.groupby("category_token").cumcount() + 1
                sd["cum"] = sd.groupby("category_token")[pnl_stake_col].cumsum() * local_scale
                sd = sd.merge(sub_counts, on="category_token", how="left")
                sd["count"] = sd["count"].fillna(0).astype(int)
                sd["subcat_title"] = sd["category_token"].astype(str) + " (" + sd["count"].astype(str) + ")"
                sd["category_token"] = pd.Categorical(sd["category_token"], categories=ordered_tokens, ordered=True)
                st.subheader(f"Evolucao por subcategoria (PnL acumulado) - {entry_kind.upper()}")
                base_sub = (
                    alt.Chart(sd)
                    .mark_line()
                    .encode(
                        x=alt.X("bet_idx:Q", title="Bet #"),
                        y=alt.Y("cum:Q", title="PnL"),
                    )
                    .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
                )
                zero_line_s = alt.Chart(sd).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
                count_text_s = (
                    alt.Chart(sd)
                    .mark_text(align="left", baseline="top", dx=4, dy=4, color="#AAAAAA", fontSize=10)
                    .encode(text=alt.Text("count:Q", format=".0f"))
                )
                chart_sub = alt.layer(zero_line_s, base_sub, count_text_s).facet(
                    facet=alt.Facet("category_token:N", sort=ordered_tokens, header=alt.Header(title="subcat_title")),
                    columns=4,
                )
                st.altair_chart(chart_sub.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)

    # Subcategorias por pista (versao simples + contador em cada facet)
    if "category_token" in plot2.columns:
        sp = plot2[plot2["category_token"].astype(str).str.len() > 0].copy()
        if not sp.empty:
            top_k = 12
            track_sizes = sp.groupby("track_name", as_index=False).size().rename(columns={"size": "count"}).sort_values("count", ascending=False)
            top_tracks = set(track_sizes.head(top_k)["track_name"].tolist())
            sp = sp[sp["track_name"].isin(top_tracks)]
            sp = sp.merge(track_sizes[["track_name", "count"]].rename(columns={"count": "track_total"}), on="track_name", how="left")
            sp["track_total"] = sp["track_total"].fillna(0).astype(int)
            sp["track_title"] = sp["track_name"].astype(str) + " (" + sp["track_total"].astype(str) + ")"

            st.subheader(f"Subcategorias por pista (PnL acumulado) - {entry_kind.upper()}")
            if x_axis_mode == "Dia":
                gp = sp.groupby(["track_name", "category_token", "date_only"], as_index=False)[[pnl_stake_col]].sum().sort_values("date_only")
                gp = gp.merge(sp[["track_name", "track_title"]].drop_duplicates(), on="track_name", how="left")
                # contador por celula (pista  subcategoria)
                cell_counts = sp.groupby(["track_name", "category_token"], as_index=False).size().rename(columns={"size": "cell_count"})
                gp = gp.merge(cell_counts, on=["track_name", "category_token"], how="left")
                gp["cum"] = gp.groupby(["track_name", "category_token"])[pnl_stake_col].cumsum() * local_scale
                base_sp = (
                    alt.Chart(gp)
                    .mark_line()
                    .encode(
                        x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                        y=alt.Y("cum:Q", title="PnL"),
                    )
                    .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
                )
                count_text_sp = (
                    alt.Chart(gp)
                    .mark_text(align="left", baseline="top", dx=4, dy=4, color="#AAAAAA", fontSize=10)
                    .encode(text=alt.Text("cell_count:Q", format=".0f"))
                )
            else:
                sp["bet_idx"] = sp.groupby(["track_name", "category_token"]).cumcount() + 1
                sp["cum"] = sp.groupby(["track_name", "category_token"])[pnl_stake_col].cumsum() * local_scale
                gp = sp[["track_name", "track_title", "category_token", "bet_idx", "cum"]].copy()
                cell_counts = sp.groupby(["track_name", "category_token"], as_index=False).size().rename(columns={"size": "cell_count"})
                gp = gp.merge(cell_counts, on=["track_name", "category_token"], how="left")
                base_sp = (
                    alt.Chart(gp)
                    .mark_line()
                    .encode(
                        x=alt.X("bet_idx:Q", title="Bet #"),
                        y=alt.Y("cum:Q", title="PnL"),
                    )
                    .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
                )
                count_text_sp = (
                    alt.Chart(gp)
                    .mark_text(align="left", baseline="top", dx=4, dy=4, color="#AAAAAA", fontSize=10)
                    .encode(text=alt.Text("cell_count:Q", format=".0f"))
                )
            zero_line_sp = alt.Chart(gp).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
            chart_sp = alt.layer(zero_line_sp, base_sp, count_text_sp).facet(
                row=alt.Facet("category_token:N", header=alt.Header(title="Subcategoria")),
                column=alt.Facet("track_title:N", header=alt.Header(title="Pista")),
            )
            st.altair_chart(chart_sp.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
    # Por numero de corredores
    if "num_runners" in plot2.columns:
        nd = plot2.dropna(subset=["num_runners"]).copy()
        if not nd.empty:
            nd["num_runners"] = pd.to_numeric(nd["num_runners"], errors="coerce").astype("Int64")
            nr_counts = nd.groupby("num_runners", as_index=False).size().rename(columns={"size": "count"})
            if x_axis_mode == "Dia":
                nd = nd.groupby(["num_runners", "date_only"], as_index=False)[[pnl_stake_col]].sum().sort_values("date_only")
                nd = nd.merge(nr_counts, on="num_runners", how="left")
                nd["count"] = nd["count"].fillna(0).astype(int)
                nd["cum"] = nd.groupby("num_runners")[pnl_stake_col].cumsum() * local_scale
                nd["nr_title"] = nd["num_runners"].astype(str) + " (" + nd["count"].astype(str) + ")"
                st.subheader(f"Evolucao por numero de corredores (PnL acumulado) - {entry_kind.upper()}")
                base_nr = (
                    alt.Chart(nd)
                    .mark_line()
                    .encode(
                        x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                        y=alt.Y("cum:Q", title="PnL"),
                    )
                    .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
                )
                zero_line_n = alt.Chart(nd).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
                chart_nr = alt.layer(zero_line_n, base_nr).facet(
                    facet=alt.Facet("nr_title:N", sort=alt.SortField(field="num_runners", order="ascending"), header=alt.Header(title="")),
                    columns=4,
                )
                st.altair_chart(chart_nr.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
            else:
                nd["bet_idx"] = nd.groupby("num_runners").cumcount() + 1
                nd["cum"] = nd.groupby("num_runners")[pnl_stake_col].cumsum() * local_scale
                nd = nd.merge(nr_counts, on="num_runners", how="left")
                nd["count"] = nd["count"].fillna(0).astype(int)
                nd["nr_title"] = nd["num_runners"].astype(str) + " (" + nd["count"].astype(str) + ")"
                st.subheader(f"Evolucao por numero de corredores (PnL acumulado) - {entry_kind.upper()}")
                base_nr = (
                    alt.Chart(nd)
                    .mark_line()
                    .encode(
                        x=alt.X("bet_idx:Q", title="Bet #"),
                        y=alt.Y("cum:Q", title="PnL"),
                    )
                    .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
                )
                zero_line_n = alt.Chart(nd).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
                chart_nr = alt.layer(zero_line_n, base_nr).facet(
                    facet=alt.Facet("nr_title:N", sort=alt.SortField(field="num_runners", order="ascending"), header=alt.Header(title="")),
                    columns=4,
                )
                st.altair_chart(chart_nr.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)


# --- Graficos cruzados: Categoria  Numero de corredores (Evolucao) ---
def _render_cross_nr_category(df_block: pd.DataFrame, entry_kind: str, *, x_axis_mode: str, ref_factor: float) -> None:
    plot = df_block.copy()
    if plot.empty or "num_runners" not in plot.columns or "category" not in plot.columns:
        return
    plot["ts"] = pd.to_datetime(plot["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
    plot = plot.dropna(subset=["ts"]).sort_values("ts")
    plot["date_only"] = plot["ts"].dt.date
    local_scale = get_scale(float(st.session_state.get("base_amount", 1.0)), ref_factor)
    plot["_pnl_stake"] = get_col(plot, "pnl_stake_ref", "pnl_stake_fixed_10")
    pnl_stake_col = "_pnl_stake"
    # Titulos
    counts = plot.groupby(["category", "num_runners"], as_index=False).size().rename(columns={"size": "count"})
    if x_axis_mode == "Dia":
        agg = plot.groupby(["category", "num_runners", "date_only"], as_index=False)[[pnl_stake_col]].sum().sort_values("date_only")
        agg = agg.merge(counts, on=["category", "num_runners"], how="left")
        agg["count"] = agg["count"].fillna(0).astype(int)
        agg["cum"] = agg.groupby(["category", "num_runners"])[pnl_stake_col].cumsum() * local_scale
        agg["facet_col"] = agg["category"].astype(str) + " (" + agg["count"].astype(str) + ")"
        base = (
            alt.Chart(agg)
            .mark_line()
            .encode(
                x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                y=alt.Y("cum:Q", title="PnL"),
            )
            .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
        )
    else:
        plot["bet_idx"] = plot.groupby(["category", "num_runners"]).cumcount() + 1
        plot["cum"] = plot.groupby(["category", "num_runners"])[pnl_stake_col].cumsum() * local_scale
        agg = plot[["category", "num_runners", "bet_idx", "cum"]].copy()
        agg = agg.merge(counts, on=["category", "num_runners"], how="left")
        agg["count"] = agg["count"].fillna(0).astype(int)
        agg["facet_col"] = agg["category"].astype(str) + " (" + agg["count"].astype(str) + ")"
        base = (
            alt.Chart(agg)
            .mark_line()
            .encode(
                x=alt.X("bet_idx:Q", title="Bet #"),
                y=alt.Y("cum:Q", title="PnL"),
            )
            .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
        )
    zero = alt.Chart(agg).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
    # Rotulo de contagem por celula (count por categoriaN)
    count_text = (
        alt.Chart(agg)
        .mark_text(align="left", baseline="top", dx=4, dy=4, color="#AAAAAA", fontSize=10)
        .encode(text=alt.Text("count:Q", format=".0f"))
    )
    st.subheader(f"Evolucao por categoria  numero de corredores - {entry_kind.upper()}")
    ch = alt.layer(zero, base, count_text).facet(
        row=alt.Facet("num_runners:O", sort="ascending", header=alt.Header(title="")),
        column=alt.Facet("facet_col:N", header=alt.Header(title="")),
    )
    st.altair_chart(ch.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)


# --- Graficos cruzados: Pista  Numero de corredores (Evolucao) ---
def _render_cross_nr_track(df_block: pd.DataFrame, entry_kind: str, *, x_axis_mode: str, ref_factor: float) -> None:
    plot = df_block.copy()
    if plot.empty or "num_runners" not in plot.columns:
        return
    plot["ts"] = pd.to_datetime(plot["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
    plot = plot.dropna(subset=["ts"]).sort_values("ts")
    plot["date_only"] = plot["ts"].dt.date
    local_scale = get_scale(float(st.session_state.get("base_amount", 1.0)), ref_factor)
    plot["_pnl_stake"] = get_col(plot, "pnl_stake_ref", "pnl_stake_fixed_10")
    pnl_stake_col = "_pnl_stake"
    # Seleciona Top K pistas por quantidade
    top_k = 12
    track_sizes = plot.groupby("track_name", as_index=False).size().rename(columns={"size": "count"}).sort_values("count", ascending=False)
    top_tracks = set(track_sizes.head(top_k)["track_name"].tolist())
    plot = plot[plot["track_name"].isin(top_tracks)]
    counts = plot.groupby(["track_name", "num_runners"], as_index=False).size().rename(columns={"size": "count"})
    plot = plot.merge(track_sizes[["track_name", "count"]].rename(columns={"count": "track_total"}), on="track_name", how="left")
    if x_axis_mode == "Dia":
        agg = plot.groupby(["track_name", "num_runners", "date_only"], as_index=False)[[pnl_stake_col]].sum().sort_values("date_only")
        agg = agg.merge(counts, on=["track_name", "num_runners"], how="left")
        agg["count"] = agg["count"].fillna(0).astype(int)
        agg["cum"] = agg.groupby(["track_name", "num_runners"])[pnl_stake_col].cumsum() * local_scale
        agg["facet_col"] = agg["track_name"].astype(str) + " (" + agg["count"].astype(str) + ")"
        base = (
            alt.Chart(agg)
            .mark_line()
            .encode(
                x=alt.X("date_only:T", title="", axis=alt.Axis(format="%Y-%m-%d")),
                y=alt.Y("cum:Q", title="PnL"),
            )
            .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
        )
    else:
        plot["bet_idx"] = plot.groupby(["track_name", "num_runners"]).cumcount() + 1
        plot["cum"] = plot.groupby(["track_name", "num_runners"])[pnl_stake_col].cumsum() * local_scale
        agg = plot[["track_name", "num_runners", "bet_idx", "cum"]].copy()
        agg = agg.merge(counts, on=["track_name", "num_runners"], how="left")
        agg["count"] = agg["count"].fillna(0).astype(int)
        agg["facet_col"] = agg["track_name"].astype(str) + " (" + agg["count"].astype(str) + ")"
        base = (
            alt.Chart(agg)
            .mark_line()
            .encode(
                x=alt.X("bet_idx:Q", title="Bet #"),
                y=alt.Y("cum:Q", title="PnL"),
            )
            .properties(width=SMALL_CHART_WIDTH, height=SMALL_CHART_HEIGHT)
        )
    zero = alt.Chart(agg).mark_rule(color="red", strokeWidth=1).encode(y=alt.datum(0))
    # Rotulo de contagem por celula (count por pistaN)
    count_text = (
        alt.Chart(agg)
        .mark_text(align="left", baseline="top", dx=4, dy=4, color="#AAAAAA", fontSize=10)
        .encode(text=alt.Text("count:Q", format=".0f"))
    )
    st.subheader(f"Evolucao por pista  numero de corredores - {entry_kind.upper()}")
    ch = alt.layer(zero, base, count_text).facet(
        row=alt.Facet("num_runners:O", sort="ascending", header=alt.Header(title="")),
        column=alt.Facet("facet_col:N", header=alt.Header(title="")),
    )
    st.altair_chart(ch.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
