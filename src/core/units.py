"""
Utilitários para lidar com colunas de unidades (ref = 1) e legado (_fixed_10).

Regra:
- Se o dataset já tem colunas *_ref, usamos fator de referência = 1.
- Caso contrário, assumimos o legado *_fixed_10 com fator = 10.
- get_scale(base_units, ref_factor) reescala valores para a unidade solicitada.
"""

from __future__ import annotations

import pandas as pd


def get_ref_factor(df: pd.DataFrame) -> float:
    """
    Retorna 1.0 se ao menos uma coluna canônica *_ref existir (stake_ref, pnl_stake_ref, liability_ref),
    caso contrário 10.0 (legado).
    """
    canonical_refs = {"stake_ref", "pnl_stake_ref", "liability_ref"}
    has_ref = any(col in canonical_refs for col in df.columns)
    return 1.0 if has_ref else 10.0


def get_col(df: pd.DataFrame, preferred: str, fallback: str):
    """
    Retorna a série preferida se existir, senão a série de fallback.
    Lança KeyError se nenhuma das duas colunas existir.
    """
    if preferred in df.columns:
        return df[preferred]
    if fallback in df.columns:
        return df[fallback]
    raise KeyError(f"Nenhuma das colunas foi encontrada: {preferred}, {fallback}")


def get_scale(base_units: float, ref_factor: float) -> float:
    """Retorna o fator de escala para reexpressar valores na unidade desejada."""
    return float(base_units) / float(ref_factor)


def to_bool_series(s: pd.Series) -> pd.Series:
    """
    Normaliza Series para bool: aceita bool, números (1/0), strings em {"true","1","t","yes","y","sim"}.
    NaN vira False.
    """
    if s is None:
        return pd.Series(dtype=bool)
    if s.dtype == bool:
        return s
    true_tokens = {"true", "1", "t", "yes", "y", "sim"}
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float).apply(lambda v: bool(v == 1))
    return s.fillna("").astype(str).str.strip().str.lower().apply(lambda v: v in true_tokens)
