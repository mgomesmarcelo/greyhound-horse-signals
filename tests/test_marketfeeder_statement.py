"""Leitura do extrato (statement) do MarketFeeder no dashboard de galgos.

Antes este teste ficava dentro do próprio dashboard e rodava toda vez que o app abria.
"""
import pandas as pd

from src.core.strategy_csv import _is_likely_marketfeeder_statement_csv
from src.greyhounds.dashboard.metrics import _calc_drawdown_series
from src.greyhounds.dashboard.statement import parse_marketfeeder_statement

# CSV mínimo sem header: type, env, placed_dt, sport, event_path, selection, stake, price,
# profit, balance, trigger (11 colunas).
CSV_MINIMAL = (
    b"Back,LIVE,09/02/2025 10:30:00,,Greyhound Racing / SIS / 10:32 Harlow 9th Feb - D5 238m - Win,"
    b"\"3. Some Dog\",1.5,2.5,1.25,100.5,trigger1\n"
    b"Market P/L,LIVE,09/02/2025 11:00:00,,Greyhound Racing,,,,,2.5,103,\n"
)


def test_parse_marketfeeder_statement():
    df_bets, df_pl, total_comm = parse_marketfeeder_statement(CSV_MINIMAL)
    assert isinstance(df_bets, pd.DataFrame)
    assert isinstance(df_pl, pd.DataFrame)
    assert isinstance(total_comm, (int, float))
    assert len(df_bets) == 1, "deve haver 1 aposta Back"
    assert len(df_pl) == 1, "deve haver 1 linha Market P/L"
    for col in ("entry_type", "selection_trap", "selection_name", "join_key_stmt"):
        assert col in df_bets.columns
    assert df_bets["entry_type"].iloc[0] == "back"
    assert df_bets["selection_trap"].iloc[0] == 3
    assert "Some Dog" in str(df_bets["selection_name"].iloc[0])
    assert _is_likely_marketfeeder_statement_csv(CSV_MINIMAL)
    assert not _is_likely_marketfeeder_statement_csv(b"strategy_name,rule_select_label\n,x")


def test_drawdown_is_the_largest_fall_from_a_peak():
    # Lucro acumulado: 2, 1, -2, 2, 1. O pico é 2 e o fundo depois dele é -2: drawdown -4.
    assert _calc_drawdown_series(pd.Series([2.0, -1.0, -3.0, 4.0, -1.0])) == -4.0
    assert _calc_drawdown_series(pd.Series([1.0, 1.0])) == 0.0
    assert _calc_drawdown_series(pd.Series(dtype=float)) == 0.0
