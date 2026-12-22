"""src/core/units.py: colunas na unidade de referência (*_ref, stake 1) e no legado (*_fixed_10)."""
import pandas as pd
import pytest

from src.core.units import get_col, get_ref_factor, get_scale, to_bool_series


@pytest.mark.parametrize(
    "columns, expected",
    [
        (["stake_ref", "pnl_stake_ref"], 1.0),
        (["liability_ref"], 1.0),
        (["stake_fixed_10", "pnl_stake_fixed_10"], 10.0),
    ],
)
def test_get_ref_factor(columns, expected):
    df = pd.DataFrame({col: [1.0] for col in columns})
    assert get_ref_factor(df) == expected


def test_get_col_prefers_the_ref_column_and_falls_back_to_legacy():
    df_ref = pd.DataFrame({"stake_ref": [1, 2]})
    df_legacy = pd.DataFrame({"stake_fixed_10": [10, 20]})
    assert get_col(df_ref, "stake_ref", "stake_fixed_10").tolist() == [1, 2]
    assert get_col(df_legacy, "stake_ref", "stake_fixed_10").tolist() == [10, 20]
    with pytest.raises(KeyError):
        get_col(pd.DataFrame({"other": [1]}), "stake_ref", "stake_fixed_10")


def test_get_scale():
    assert get_scale(1.0, 1.0) == 1.0
    assert get_scale(1.0, 10.0) == 0.1


def test_to_bool_series():
    assert to_bool_series(pd.Series([True, False])).tolist() == [True, False]
    assert to_bool_series(pd.Series([1, 0, 2])).tolist() == [True, False, False]
    assert to_bool_series(pd.Series(["true", "SIM", "no", None])).tolist() == [True, True, False, False]
