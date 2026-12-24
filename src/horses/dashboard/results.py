"""Resultados: blocos de BACK e LAY e gráficos por recorte."""

import pandas as pd

from src.horses.dashboard.charts import (
    _render_cross_nr_category,
    _render_cross_nr_track,
    _render_small_charts,
)
from src.horses.dashboard.panels import render_block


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
