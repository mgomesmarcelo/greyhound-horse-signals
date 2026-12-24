"""Métricas de resultado: lucro, ROI, assertividade e drawdown."""

from typing import Optional, Tuple

import pandas as pd


def _calc_drawdown_series(series: pd.Series) -> float:
    """Drawdown maximo (peak-to-trough) sobre serie cumulativa de profit."""
    if series.empty:
        return 0.0
    cum = series.cumsum()
    running_max = cum.cummax()
    drawdown = cum - running_max
    return float(drawdown.min()) if not drawdown.empty else 0.0


def compute_export_pnl_roi(
    filt_df: pd.DataFrame,
    entry_type: str,
    base_amount: float,
) -> Tuple[Optional[float], Optional[float]]:
    """Calcula PNL e ROI para o export. Retorna (export_pnl, export_roi_pct). ROI em percentual (ex.: 6.8)."""
    if filt_df is None or filt_df.empty:
        return (None, None)
    if entry_type == "back":
        summary = _compute_summary_metrics(filt_df, "back", base_amount)
        return (summary["pnl_stake"], (summary["roi_stake"] * 100.0) if summary["roi_stake"] is not None else None)
    if entry_type == "lay":
        summary = _compute_summary_metrics(filt_df, "lay", base_amount)
        return (summary["pnl_stake"], (summary["roi_stake"] * 100.0) if summary["roi_stake"] is not None else None)
    back_df = filt_df[filt_df["entry_type"] == "back"] if "entry_type" in filt_df.columns else filt_df.iloc[0:0]
    lay_df = filt_df[filt_df["entry_type"] == "lay"] if "entry_type" in filt_df.columns else filt_df.iloc[0:0]
    s_back = _compute_summary_metrics(back_df, "back", base_amount)
    s_lay = _compute_summary_metrics(lay_df, "lay", base_amount)
    export_pnl = s_back["pnl_stake"] + s_lay["pnl_stake"]
    total_base = s_back["base_stake"] + s_lay["base_stake"]
    export_roi_pct = (export_pnl / total_base * 100.0) if total_base > 0 else 0.0
    return (export_pnl, export_roi_pct)


def _calc_drawdown(series: pd.Series) -> float:
    """Retorna o drawdown máximo (maior perda acumulada) em valor negativo."""
    if series.empty:
        return 0.0
    running_max = series.cummax()
    drawdown = series - running_max
    return float(drawdown.min()) if not drawdown.empty else 0.0


def _compute_summary_metrics(df_block: pd.DataFrame, entry_kind: str, base_amount: float) -> dict[str, float]:
    """Calcula métricas agregadas usadas nos cabeçalhos, mensais e curvas."""
    metrics: dict[str, float] = {
        "tracks": 0,
        "signals": 0,
        "greens": 0,
        "reds": 0,
        "avg_bsp": 0.0,
        "accuracy": 0.0,
        "base_stake": 0.0,
        "pnl_stake": 0.0,
        "roi_stake": 0.0,
        "min_pnl_stake": 0.0,
        "drawdown_stake": 0.0,
    }
    if df_block is None or df_block.empty:
        return metrics

    scale_factor = base_amount
    metrics["tracks"] = int(df_block["track_name"].nunique())
    metrics["signals"] = int(len(df_block))
    metrics["greens"] = int(df_block["is_green"].eq(True).sum())
    metrics["reds"] = int(metrics["signals"] - metrics["greens"])

    if entry_kind == "lay":
        metrics["avg_bsp"] = float(df_block["lay_target_bsp"].mean())
    else:
        metrics["avg_bsp"] = float(df_block["back_target_bsp"].mean())
    metrics["accuracy"] = (metrics["greens"] / metrics["signals"]) if metrics["signals"] > 0 else 0.0

    if entry_kind == "lay":
        total_base_stake10 = float(df_block["liability_from_stake_fixed_10"].sum())
    else:
        total_base_stake10 = 1.0 * metrics["signals"]
    total_pnl_stake10 = float(df_block["pnl_stake_fixed_10"].sum())
    metrics["base_stake"] = total_base_stake10 * scale_factor
    metrics["pnl_stake"] = total_pnl_stake10 * scale_factor
    metrics["roi_stake"] = (metrics["pnl_stake"] / metrics["base_stake"]) if metrics["base_stake"] > 0 else 0.0

    sort_col = "race_ts" if "race_ts" in df_block.columns else ("race_time_iso" if "race_time_iso" in df_block.columns else None)
    ordered = df_block.sort_values(sort_col) if sort_col else df_block
    cumulative_stake = (ordered["pnl_stake_fixed_10"] * scale_factor).cumsum()
    metrics["min_pnl_stake"] = float(cumulative_stake.min()) if not cumulative_stake.empty else 0.0
    metrics["drawdown_stake"] = _calc_drawdown(cumulative_stake)

    if entry_kind == "lay":
        metrics["stake_liab"] = float(df_block["stake_for_liability_10"].sum()) * scale_factor
        total_pnl_liab10 = float(df_block["pnl_liability_fixed_10"].sum())
        metrics["pnl_liab"] = total_pnl_liab10 * scale_factor
        metrics["roi_liab"] = (metrics["pnl_liab"] / (base_amount * metrics["signals"])) if metrics["signals"] > 0 and base_amount > 0 else 0.0

        cumulative_liab = (ordered["pnl_liability_fixed_10"] * scale_factor).cumsum()
        metrics["min_pnl_liab"] = float(cumulative_liab.min()) if not cumulative_liab.empty else 0.0
        metrics["drawdown_liab"] = _calc_drawdown(cumulative_liab)
    return metrics
