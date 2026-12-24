"""Métricas de resultado: lucro, ROI, assertividade e drawdown."""

import pandas as pd

from src.core.units import get_ref_factor, get_scale, get_col


def _calc_drawdown(series: pd.Series) -> float:
    """Retorna o drawdown máximo (maior perda acumulada) em valor negativo."""
    if series.empty:
        return 0.0
    running_max = series.cummax()
    drawdown = series - running_max
    return float(drawdown.min()) if not drawdown.empty else 0.0


# Teste rápido de assertividade esperado:
# signals=10, greens=6 -> accuracy=0.6 -> 60.00%
# signals=0, greens=0 -> accuracy=0.0 -> 0.00%


def _compute_summary_metrics(df_block: pd.DataFrame, entry_kind: str, base_amount: float, *, ref_factor: float) -> dict[str, float]:
    """Calcula métricas agregadas usadas no cabeçalho e no relatório mensal."""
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

    ref_factor = ref_factor if ref_factor else get_ref_factor(df_block)
    scale_factor = get_scale(base_amount, ref_factor)
    metrics["tracks"] = int(df_block["track_name"].nunique())
    metrics["signals"] = int(len(df_block))
    metrics["greens"] = int(df_block["is_green"].eq(True).sum())
    metrics["reds"] = int(metrics["signals"] - metrics["greens"])
    metrics["accuracy"] = (metrics["greens"] / metrics["signals"]) if metrics["signals"] > 0 else 0.0

    if entry_kind == "lay":
        metrics["avg_bsp"] = float(df_block["lay_target_bsp"].mean())
    else:
        metrics["avg_bsp"] = float(df_block["back_target_bsp"].mean())

    # Séries canônicas
    stake_series = get_col(df_block, "stake_ref", "stake_fixed_10")
    pnl_stake_series = get_col(df_block, "pnl_stake_ref", "pnl_stake_fixed_10")

    liability_series = get_col(df_block, "liability_ref", "liability_fixed_10")
    pnl_liab_series = get_col(df_block, "pnl_liability_ref", "pnl_liability_fixed_10") if entry_kind == "lay" else None

    exposure_series = get_col(df_block, "liability_from_stake_ref", "liability_from_stake_fixed_10")

    # Stake ROI: PnL stake / base stake (ambos reescalados)
    total_base_stake_raw = float(stake_series.sum())
    total_pnl_stake_raw = float(pnl_stake_series.sum())
    metrics["base_stake"] = total_base_stake_raw * scale_factor
    metrics["pnl_stake"] = total_pnl_stake_raw * scale_factor
    metrics["roi_stake"] = (metrics["pnl_stake"] / metrics["base_stake"]) if metrics["base_stake"] > 0 else 0.0

    # ROI exposição (PnL stake / liability derivada da stake) – opcional, mantido como campo separado
    total_exposure_raw = float(exposure_series.sum())
    metrics["roi_stake_exposure"] = (metrics["pnl_stake"] / (total_exposure_raw * scale_factor)) if total_exposure_raw > 0 else 0.0

    ordered = df_block.sort_values("race_time_iso")
    cumulative_stake = (get_col(ordered, "pnl_stake_ref", "pnl_stake_fixed_10") * scale_factor).cumsum()
    metrics["min_pnl_stake"] = float(cumulative_stake.min()) if not cumulative_stake.empty else 0.0
    metrics["drawdown_stake"] = _calc_drawdown(cumulative_stake)

    if entry_kind == "lay":
        # Liability ROI: PnL liability / base liability (ambos reescalados)
        total_base_liab_raw = float(liability_series.sum())
        metrics["stake_liab"] = total_base_liab_raw * scale_factor
        total_pnl_liab_raw = float(pnl_liab_series.sum()) if pnl_liab_series is not None else 0.0
        metrics["pnl_liab"] = total_pnl_liab_raw * scale_factor
        metrics["roi_liab"] = (metrics["pnl_liab"] / metrics["stake_liab"]) if metrics["stake_liab"] > 0 else 0.0

        cumulative_liab = (get_col(ordered, "pnl_liability_ref", "pnl_liability_fixed_10") * scale_factor).cumsum()
        metrics["min_pnl_liab"] = float(cumulative_liab.min()) if not cumulative_liab.empty else 0.0
        metrics["drawdown_liab"] = _calc_drawdown(cumulative_liab)
    return metrics


def compute_export_pnl_roi(
    filt_df: pd.DataFrame,
    entry_type: str,
    base_amount: float,
    *,
    ref_factor: float,
) -> tuple[float | None, float | None]:
    """
    Calcula PNL e ROI para o export usando o mesmo caminho dos cards.
    Retorna (export_pnl, export_roi_pct); ROI em percentual (ex.: 6.8).
    Se filt vazio ou sem dados, retorna (None, None).
    """
    if filt_df is None or filt_df.empty:
        return (None, None)
    if entry_type == "back":
        summary = _compute_summary_metrics(filt_df, "back", base_amount, ref_factor=ref_factor)
        pnl = summary["pnl_stake"]
        roi_pct = (summary["roi_stake"] * 100.0) if summary["roi_stake"] is not None else None
        return (pnl, roi_pct)
    if entry_type == "lay":
        summary = _compute_summary_metrics(filt_df, "lay", base_amount, ref_factor=ref_factor)
        pnl = summary["pnl_stake"]
        roi_pct = (summary["roi_stake"] * 100.0) if summary["roi_stake"] is not None else None
        return (pnl, roi_pct)
    # both
    back_df = filt_df[filt_df["entry_type"] == "back"] if "entry_type" in filt_df.columns else filt_df.iloc[0:0]
    lay_df = filt_df[filt_df["entry_type"] == "lay"] if "entry_type" in filt_df.columns else filt_df.iloc[0:0]
    s_back = _compute_summary_metrics(back_df, "back", base_amount, ref_factor=ref_factor)
    s_lay = _compute_summary_metrics(lay_df, "lay", base_amount, ref_factor=ref_factor)
    export_pnl = s_back["pnl_stake"] + s_lay["pnl_stake"]
    total_base = s_back["base_stake"] + s_lay["base_stake"]
    export_roi_pct = (export_pnl / total_base * 100.0) if total_base > 0 else 0.0
    return (export_pnl, export_roi_pct)


def _calc_drawdown_series(series: pd.Series) -> float:
    """Drawdown maximo (peak-to-trough) sobre serie cumulativa de profit."""
    if series.empty:
        return 0.0
    cum = series.cumsum()
    running_max = cum.cummax()
    drawdown = cum - running_max
    return float(drawdown.min()) if not drawdown.empty else 0.0
