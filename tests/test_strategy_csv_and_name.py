"""Nome das estratégias e leitura do CSV de estratégias exportado pelos dashboards."""
import io

from src.core.strategy_csv import parse_strategies_csv
from src.core.strategy_name import format_strategy_name


def test_format_strategy_name():
    name = format_strategy_name(
        "terceiro_queda50", "top3", "WIN", "Ambos",
        tracks_ms=["Romford", "Hove"], cats_ms=["D", "A"], bsp_low=2, bsp_high=10.5,
    )
    assert name == "terceiro_queda50 • top3 • win • both • pistas:2 • cats:A,D • BSP:2.0–10.5"
    assert format_strategy_name("r", "s", "win", "back") == "r • s • win • back • pistas:ALL • cats:ALL • BSP:-"


def test_format_strategy_name_ascii_variant_used_by_horses():
    name = format_strategy_name(
        "forecast_odds", "forecast", "place", "lay",
        tracks_ms=["Ascot"], bsp_low=1.5, bsp_high=3, sep=" * ", dash="-",
    )
    assert name == "forecast_odds * forecast * place * lay * pista:Ascot * cats:ALL * BSP:1.5-3.0"


def test_parse_strategies_csv():
    csv_bytes = (
        "strategy_name,rule_select_label,tracks_ms,only_value_bets\n"
        '"terceiro_queda50 • top3 • win • back • PNL: 12.3","terceiro_queda50","[""Romford"", ""Hove""]",yes\n'
    ).encode("utf-8")
    assert parse_strategies_csv(io.BytesIO(csv_bytes)) == [
        {
            # o PNL salvo no nome é descartado; colunas JSON viram listas; "yes" vira True
            "strategy_name": "terceiro_queda50 • top3 • win • back",
            "rule_select_label": "terceiro_queda50",
            "tracks_ms": ["Romford", "Hove"],
            "only_value_bets": True,
        }
    ]


def test_parse_strategies_csv_rejects_a_marketfeeder_statement():
    statement = b"Back,LIVE,09/02/2025 10:30:00,,Greyhound Racing,\"3. Some Dog\",1.5,2.5,1.25,100.5,t\n"
    assert parse_strategies_csv(io.BytesIO(statement)) == []
    assert parse_strategies_csv(None) == []
