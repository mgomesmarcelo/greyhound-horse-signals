"""Gráficos de desempenho: dia da semana, horário, número de corredores, posição no forecast, categoria e pista."""

import re

import pandas as pd
import streamlit as st
import altair as alt

from src.horses.dashboard.filters import (
    NR_BUCKET_LABELS,
    _bucket_num_runners,
    _compute_hour_bucket_series,
)


# Tamanho padrão dos gráficos pequenos dos painéis de desempenho.
SMALL_CHART_WIDTH = 360
SMALL_CHART_HEIGHT = 180


def _render_weekday_perf(df_block: pd.DataFrame, entry_kind: str) -> None:
    if df_block.empty or "race_time_iso" not in df_block.columns:
        return
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = base_amount
    plot = df_block.copy()
    plot["ts"] = pd.to_datetime(plot["race_time_iso"], errors="coerce")
    plot = plot.dropna(subset=["ts"]).sort_values("ts")
    if plot.empty:
        return
    plot["date_only"] = plot["ts"].dt.date
    daily = (
        plot.groupby("date_only", as_index=False)[["pnl_stake_fixed_10", "pnl_liability_fixed_10"]]
        .sum()
        .sort_values("date_only")
    )
    daily["weekday"] = pd.to_datetime(daily["date_only"]).dt.weekday
    wd_order = [0, 1, 2, 3, 4, 5, 6]
    wd_names = {0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sab", 6: "Dom"}
    wd_order_names = [wd_names[w] for w in wd_order]
    by_wd = daily.groupby("weekday", as_index=False)[["pnl_stake_fixed_10", "pnl_liability_fixed_10"]].sum()
    by_wd["weekday_name"] = by_wd["weekday"].map(wd_names)
    by_wd["weekday_name"] = pd.Categorical(by_wd["weekday_name"], categories=wd_order_names, ordered=True)
    by_wd["pnl_stake"] = by_wd["pnl_stake_fixed_10"] * scale_factor
    if entry_kind == "lay":
        by_wd["pnl_liab"] = by_wd["pnl_liability_fixed_10"] * scale_factor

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


def _render_hour_bucket_perf(df_block: pd.DataFrame, entry_kind: str) -> None:
    """Barra por faixa horaria (mesmos buckets do filtro)."""
    if df_block.empty or "race_time_iso" not in df_block.columns:
        return
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = base_amount
    plot = df_block.copy()
    plot["hour_bucket"] = _compute_hour_bucket_series(plot["race_time_iso"])
    plot = plot.dropna(subset=["hour_bucket"])
    if plot.empty:
        return
    plot["_pnl_stake"] = plot["pnl_stake_fixed_10"]
    plot["_pnl_liab"] = plot["pnl_liability_fixed_10"] if entry_kind == "lay" else pd.Series(0.0, index=plot.index)
    bucket_order = ["08:00-12:00", "12:01-16:00", "16:01-20:00", "20:01-23:59"]
    by_bucket = plot.groupby("hour_bucket", as_index=False)[["_pnl_stake", "_pnl_liab"]].sum()
    by_bucket = by_bucket[by_bucket["hour_bucket"].isin(bucket_order)]
    if by_bucket.empty:
        return
    by_bucket["hour_bucket"] = pd.Categorical(by_bucket["hour_bucket"], categories=bucket_order, ordered=True)
    by_bucket = by_bucket.sort_values("hour_bucket")
    by_bucket["pnl_stake"] = by_bucket["_pnl_stake"] * scale_factor
    if entry_kind == "lay":
        by_bucket["pnl_liab"] = by_bucket["_pnl_liab"] * scale_factor
    zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
    bar_stake = (
        alt.Chart(by_bucket)
        .mark_bar()
        .encode(
            x=alt.X("hour_bucket:N", sort=bucket_order, title=""),
            y=alt.Y("pnl_stake:Q", title="PnL"),
        )
        .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
    )
    stake_chart = alt.layer(zero_line, bar_stake)
    with st.expander("Desempenho por faixa horaria (PnL agregado)", expanded=False):
        if entry_kind == "lay":
            zero_line_liab = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
            bar_liab = (
                alt.Chart(by_bucket)
                .mark_bar(color="#8888FF")
                .encode(
                    x=alt.X("hour_bucket:N", sort=bucket_order, title=""),
                    y=alt.Y("pnl_liab:Q", title="PnL"),
                )
                .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
            )
            st.altair_chart(
                alt.vconcat(
                    stake_chart.properties(title="Stake"),
                    alt.layer(zero_line_liab, bar_liab).properties(title="Liability"),
                ).resolve_scale(y="independent").configure_view(stroke="#888", strokeWidth=1),
                use_container_width=True,
            )
        else:
            st.altair_chart(stake_chart.configure_view(stroke="#888", strokeWidth=1).properties(title="Stake"), use_container_width=True)


def _render_num_runners_perf(df_block: pd.DataFrame, entry_kind: str) -> None:
    """Barra por numero de corredores (bucket: 1-4, 5-8, etc.)."""
    if df_block.empty:
        return
    plot = df_block.copy()
    if "num_runners_bucket" not in plot.columns and "num_runners" in plot.columns:
        plot["num_runners_bucket"] = _bucket_num_runners(plot["num_runners"])
    if "num_runners_bucket" not in plot.columns:
        return
    plot = plot.dropna(subset=["num_runners_bucket"])
    if plot.empty:
        return
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = base_amount
    plot["_pnl_stake"] = pd.to_numeric(plot["pnl_stake_fixed_10"], errors="coerce").fillna(0.0)
    plot["_pnl_liab"] = pd.to_numeric(plot["pnl_liability_fixed_10"], errors="coerce").fillna(0.0) if entry_kind == "lay" else pd.Series(0.0, index=plot.index)
    by_nr = plot.groupby("num_runners_bucket", as_index=False)[["_pnl_stake", "_pnl_liab"]].sum()
    bucket_order = [b for b in NR_BUCKET_LABELS if b in by_nr["num_runners_bucket"].tolist()]
    if not bucket_order:
        return
    by_nr = by_nr[by_nr["num_runners_bucket"].isin(bucket_order)]
    by_nr["num_runners_bucket"] = pd.Categorical(by_nr["num_runners_bucket"], categories=bucket_order, ordered=True)
    by_nr = by_nr.sort_values("num_runners_bucket")
    by_nr["pnl_stake"] = by_nr["_pnl_stake"] * scale_factor
    if entry_kind == "lay":
        by_nr["pnl_liab"] = by_nr["_pnl_liab"] * scale_factor
    zero_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
    bar_stake = (
        alt.Chart(by_nr)
        .mark_bar()
        .encode(
            x=alt.X("num_runners_bucket:N", sort=bucket_order, title=""),
            y=alt.Y("pnl_stake:Q", title="PnL"),
        )
        .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
    )
    stake_chart = alt.layer(zero_line, bar_stake)
    with st.expander("Desempenho por numero de corredores (PnL agregado)", expanded=False):
        if entry_kind == "lay":
            zero_line_liab = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="red", strokeWidth=1).encode(y="y:Q")
            bar_liab = (
                alt.Chart(by_nr)
                .mark_bar(color="#8888FF")
                .encode(
                    x=alt.X("num_runners_bucket:N", sort=bucket_order, title=""),
                    y=alt.Y("pnl_liab:Q", title="PnL"),
                )
                .properties(width=SMALL_CHART_WIDTH * 2, height=SMALL_CHART_HEIGHT)
            )
            st.altair_chart(
                alt.vconcat(
                    stake_chart.properties(title="Stake"),
                    alt.layer(zero_line_liab, bar_liab).properties(title="Liability"),
                ).resolve_scale(y="independent").configure_view(stroke="#888", strokeWidth=1),
                use_container_width=True,
            )
        else:
            st.altair_chart(stake_chart.configure_view(stroke="#888", strokeWidth=1).properties(title="Stake"), use_container_width=True)


def _render_forecast_rank_perf(df_block: pd.DataFrame, entry_kind: str) -> None:
    """Barra por forecast_rank (quando regra e forecast_odds e ha coluna forecast_rank)."""
    if df_block.empty or "forecast_rank" not in df_block.columns:
        return
    base_amount = float(st.session_state.get("base_amount", 1.0))
    scale_factor = base_amount
    plot = df_block.copy()
    plot["forecast_rank"] = pd.to_numeric(plot["forecast_rank"], errors="coerce")
    plot = plot.dropna(subset=["forecast_rank"])
    if plot.empty:
        return
    plot["_pnl_stake"] = plot["pnl_stake_fixed_10"]
    plot["_pnl_liab"] = plot["pnl_liability_fixed_10"] if entry_kind == "lay" else pd.Series(0.0, index=plot.index)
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
            st.altair_chart(
                alt.vconcat(
                    stake_chart.properties(title="Stake"),
                    alt.layer(zero_line_liab, bar_liab).properties(title="Liability"),
                ).resolve_scale(y="independent").configure_view(stroke="#888", strokeWidth=1),
                use_container_width=True,
            )
        else:
            st.altair_chart(stake_chart.configure_view(stroke="#888", strokeWidth=1).properties(title="Stake"), use_container_width=True)


# Gráficos menores e cruzados (portados do modelo)
def _render_small_charts(df_block: pd.DataFrame, entry_kind: str, *, x_axis_mode: str) -> None:
    plot2 = df_block.copy()
    if plot2.empty or "race_time_iso" not in plot2.columns:
        return
    plot2["ts"] = pd.to_datetime(plot2["race_time_iso"], errors="coerce")
    plot2 = plot2.dropna(subset=["ts"]).sort_values("ts")
    plot2["date_only"] = plot2["ts"].dt.date
    local_scale = float(st.session_state.get("base_amount", 1.0))

    # Por pista
    if x_axis_mode == "Dia":
        td = plot2.groupby(["track_name", "date_only"], as_index=False)[["pnl_stake_fixed_10"]].sum().sort_values("date_only")
        if not td.empty:
            td["cum"] = td.groupby("track_name")["pnl_stake_fixed_10"].cumsum() * local_scale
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
        plot2["bet_idx"] = plot2.groupby("track_name").cumcount() + 1
        plot2["cum"] = plot2.groupby("track_name")["pnl_stake_fixed_10"].cumsum() * local_scale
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

    # Por categoria
    if "category" in plot2.columns:
        cd = plot2[plot2["category"].astype(str).str.len() > 0].copy()
        if not cd.empty:
            cat_counts = cd.groupby("category", as_index=False).size().rename(columns={"size": "count"})
            if x_axis_mode == "Dia":
                cd = cd.groupby(["category", "date_only"], as_index=False)[["pnl_stake_fixed_10"]].sum().sort_values("date_only")
                cd = cd.merge(cat_counts, on="category", how="left")
                cd["count"] = cd["count"].fillna(0).astype(int)
                cd["cum"] = cd.groupby("category")["pnl_stake_fixed_10"].cumsum() * local_scale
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
                cd["bet_idx"] = cd.groupby("category").cumcount() + 1
                cd["cum"] = cd.groupby("category")["pnl_stake_fixed_10"].cumsum() * local_scale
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

    # Por subcategoria
    if "category_token" in plot2.columns:
        sd = plot2[plot2["category_token"].astype(str).str.len() > 0].copy()
        if not sd.empty:
            sub_counts = sd.groupby("category_token", as_index=False).size().rename(columns={"size": "count"})

            def _subkey(x: str) -> tuple[str, int]:
                m = re.match(r"^([A-Z]+)(\d+)$", str(x))
                if m:
                    return (m.group(1), int(m.group(2)))
                m2 = re.match(r"^([A-Z]+)", str(x))
                return ((m2.group(1) if m2 else str(x)), 0)

            ordered_tokens = sorted(sub_counts["category_token"].astype(str).unique().tolist(), key=_subkey)
            if x_axis_mode == "Dia":
                sd = sd.groupby(["category_token", "date_only"], as_index=False)[["pnl_stake_fixed_10"]].sum().sort_values("date_only")
                sd = sd.merge(sub_counts, on="category_token", how="left")
                sd["count"] = sd["count"].fillna(0).astype(int)
                sd["cum"] = sd.groupby("category_token")["pnl_stake_fixed_10"].cumsum() * local_scale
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
                sd["cum"] = sd.groupby("category_token")["pnl_stake_fixed_10"].cumsum() * local_scale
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

    # Por numero de corredores (faixas)
    if "num_runners_bucket" in plot2.columns:
        nd = plot2.dropna(subset=["num_runners_bucket"]).copy()
        if not nd.empty:
            nd["nr_bucket"] = pd.Categorical(nd["num_runners_bucket"], categories=NR_BUCKET_LABELS, ordered=True)
            nr_counts = nd.groupby("nr_bucket", as_index=False, observed=False).size().rename(columns={"size": "count"})
            if x_axis_mode == "Dia":
                nd = (
                    nd.groupby(["nr_bucket", "date_only"], as_index=False, observed=False)[["pnl_stake_fixed_10"]]
                    .sum()
                    .sort_values("date_only")
                )
                nd = nd.merge(nr_counts, on="nr_bucket", how="left")
                nd["count"] = nd["count"].fillna(0).astype(int)
                nd["cum"] = nd.groupby("nr_bucket", observed=False)["pnl_stake_fixed_10"].cumsum() * local_scale
                nd["nr_title"] = nd["nr_bucket"].astype(str) + " (" + nd["count"].astype(str) + ")"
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
                    facet=alt.Facet("nr_bucket:N", sort=NR_BUCKET_LABELS, header=alt.Header(title="")),
                    columns=4,
                )
                st.altair_chart(chart_nr.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
            else:
                nd["bet_idx"] = nd.groupby("nr_bucket", observed=False).cumcount() + 1
                nd["cum"] = nd.groupby("nr_bucket", observed=False)["pnl_stake_fixed_10"].cumsum() * local_scale
                nd = nd.merge(nr_counts, on="nr_bucket", how="left")
                nd["count"] = nd["count"].fillna(0).astype(int)
                nd["nr_title"] = nd["nr_bucket"].astype(str) + " (" + nd["count"].astype(str) + ")"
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
                    facet=alt.Facet("nr_bucket:N", sort=NR_BUCKET_LABELS, header=alt.Header(title="")),
                    columns=4,
                )
                st.altair_chart(chart_nr.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)


def _render_cross_nr_category(df_block: pd.DataFrame, entry_kind: str, *, x_axis_mode: str) -> None:
    plot = df_block.copy()
    if plot.empty or "num_runners_bucket" not in plot.columns or "category" not in plot.columns or "race_time_iso" not in plot.columns:
        return
    plot["ts"] = pd.to_datetime(plot["race_time_iso"], errors="coerce")
    plot = plot.dropna(subset=["ts"]).sort_values("ts")
    plot["date_only"] = plot["ts"].dt.date
    local_scale = float(st.session_state.get("base_amount", 1.0))
    plot["nr_bucket"] = pd.Categorical(plot["num_runners_bucket"], categories=NR_BUCKET_LABELS, ordered=True)
    counts = plot.groupby(["category", "nr_bucket"], as_index=False, observed=False).size().rename(columns={"size": "count"})
    if x_axis_mode == "Dia":
        agg = plot.groupby(["category", "nr_bucket", "date_only"], as_index=False, observed=False)[["pnl_stake_fixed_10"]].sum().sort_values("date_only")
        agg = agg.merge(counts, on=["category", "nr_bucket"], how="left")
        agg["count"] = agg["count"].fillna(0).astype(int)
        agg["cum"] = agg.groupby(["category", "nr_bucket"], observed=False)['pnl_stake_fixed_10'].cumsum() * local_scale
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
        plot["bet_idx"] = plot.groupby(["category", "nr_bucket"], observed=False).cumcount() + 1
        plot["cum"] = plot.groupby(["category", "nr_bucket"], observed=False)['pnl_stake_fixed_10'].cumsum() * local_scale
        agg = plot[["category", "nr_bucket", "bet_idx", "cum"]].copy()
        agg = agg.merge(counts, on=["category", "nr_bucket"], how="left")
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
    count_text = (
        alt.Chart(agg)
        .mark_text(align="left", baseline="top", dx=4, dy=4, color="#AAAAAA", fontSize=10)
        .encode(text=alt.Text("count:Q", format=".0f"))
    )
    st.subheader(f"Evolucao por categoria  numero de corredores - {entry_kind.upper()}")
    ch = alt.layer(zero, base, count_text).facet(
        row=alt.Facet("nr_bucket:N", sort=NR_BUCKET_LABELS, header=alt.Header(title="")),
        column=alt.Facet("facet_col:N", header=alt.Header(title="")),
    )
    st.altair_chart(ch.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)


def _render_cross_nr_track(df_block: pd.DataFrame, entry_kind: str, *, x_axis_mode: str) -> None:
    plot = df_block.copy()
    if plot.empty or "num_runners_bucket" not in plot.columns or "race_time_iso" not in plot.columns:
        return
    plot["ts"] = pd.to_datetime(plot["race_time_iso"], errors="coerce")
    plot = plot.dropna(subset=["ts"]).sort_values("ts")
    plot["date_only"] = plot["ts"].dt.date
    local_scale = float(st.session_state.get("base_amount", 1.0))
    top_k = 12
    track_sizes = plot.groupby("track_name", as_index=False).size().rename(columns={"size": "count"}).sort_values("count", ascending=False)
    top_tracks = set(track_sizes.head(top_k)["track_name"].tolist())
    plot = plot[plot["track_name"].isin(top_tracks)]
    plot["nr_bucket"] = pd.Categorical(plot["num_runners_bucket"], categories=NR_BUCKET_LABELS, ordered=True)
    counts = plot.groupby(["track_name", "nr_bucket"], as_index=False, observed=False).size().rename(columns={"size": "count"})
    plot = plot.merge(track_sizes[["track_name", "count"]].rename(columns={"count": "track_total"}), on="track_name", how="left")
    if x_axis_mode == "Dia":
        agg = plot.groupby(["track_name", "nr_bucket", "date_only"], as_index=False, observed=False)[["pnl_stake_fixed_10"]].sum().sort_values("date_only")
        agg = agg.merge(counts, on=["track_name", "nr_bucket"], how="left")
        agg["count"] = agg["count"].fillna(0).astype(int)
        agg["cum"] = agg.groupby(["track_name", "nr_bucket"], observed=False)['pnl_stake_fixed_10'].cumsum() * local_scale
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
        plot["bet_idx"] = plot.groupby(["track_name", "nr_bucket"], observed=False).cumcount() + 1
        plot["cum"] = plot.groupby(["track_name", "nr_bucket"], observed=False)['pnl_stake_fixed_10'].cumsum() * local_scale
        agg = plot[["track_name", "nr_bucket", "bet_idx", "cum"]].copy()
        agg = agg.merge(counts, on=["track_name", "nr_bucket"], how="left")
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
    count_text = (
        alt.Chart(agg)
        .mark_text(align="left", baseline="top", dx=4, dy=4, color="#AAAAAA", fontSize=10)
        .encode(text=alt.Text("count:Q", format=".0f"))
    )
    st.subheader(f"Evolucao por pista  numero de corredores - {entry_kind.upper()}")
    ch = alt.layer(zero, base, count_text).facet(
        row=alt.Facet("nr_bucket:N", sort=NR_BUCKET_LABELS, header=alt.Header(title="")),
        column=alt.Facet("facet_col:N", header=alt.Header(title="")),
    )
    st.altair_chart(ch.configure_view(stroke="#888", strokeWidth=1), use_container_width=True)
