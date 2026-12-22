"""P&L de cada sinal: back com stake 1, lay com liability 1, comissão da Betfair sobre o lucro.

Galgos usam comissão de 2% e cavalos de 6,5% (settings.COMMISSION_RATE de cada esporte).
Os valores esperados foram calculados à mão.
"""
import pytest

from src.greyhounds.analysis import signals as gh
from src.horses.analysis import signals as ho

TRACK, RACE = "romford", "2026-06-20T19:30"


def _tf_row(top_names):
    return {
        "track_key": TRACK,
        "race_iso": RACE,
        "top_names": top_names,
        "raw": {
            "track_name": "Romford",
            "TimeformTop1": top_names[0],
            "TimeformTop2": top_names[1],
            "TimeformTop3": top_names[2],
        },
    }


def _greyhound_index(runners):
    """runners: {nome: (volume negociado, BSP, venceu 0/1)}; o trap segue a ordem do dicionário."""
    group = {
        name: gh.RunnerBF(name, name, vol, bsp, won, trap)
        for trap, (name, (vol, bsp, won)) in enumerate(runners.items(), start=1)
    }
    return {(TRACK, RACE): group}


def _by_entry(rows):
    return {row["entry_type"]: row for row in rows}


def test_terceiro_queda50_targets_the_third_runner_by_volume():
    # Entre os 3 do Timeform, C é o 3º em volume e cai 80% em relação ao 2º (500 -> 100).
    index = _greyhound_index({"A": (1000, 2.0, 0), "B": (500, 4.0, 0), "C": (100, 6.0, 0)})
    rows = gh._calc_signals_for_race(_tf_row(["A", "B", "C"]), index, rule="terceiro_queda50")
    assert [row["entry_type"] for row in rows] == ["back", "lay"]
    assert rows[0]["back_target_name"] == "C"
    assert rows[1]["lay_target_name"] == "C"
    assert rows[0]["pct_diff_second_vs_third"] == 80.0


def test_no_signal_when_the_volume_drop_is_not_above_50_percent():
    # 500 -> 250 é uma queda de exatamente 50%: a regra exige mais de 50%.
    index = _greyhound_index({"A": (1000, 2.0, 0), "B": (500, 4.0, 0), "C": (250, 6.0, 0)})
    assert gh._calc_signals_for_race(_tf_row(["A", "B", "C"]), index) == []


def test_pnl_when_the_selection_wins():
    index = _greyhound_index({"A": (1000, 2.0, 0), "B": (500, 4.0, 0), "C": (100, 6.0, 1)})
    rows = _by_entry(gh._calc_signals_for_race(_tf_row(["A", "B", "C"]), index))
    back, lay = rows["back"], rows["lay"]
    # Back: lucro (6 - 1) x 1, menos 2% de comissão.
    assert back["pnl_stake_ref"] == pytest.approx(4.9)
    assert back["is_green"] is True
    # Lay com liability 1: perde a liability inteira. Lay com stake 1: perde (6 - 1).
    assert lay["pnl_liability_ref"] == pytest.approx(-1.0)
    assert lay["pnl_stake_ref"] == pytest.approx(-5.0)
    assert lay["is_green"] is False
    # Colunas legado: os mesmos valores x10.
    assert back["pnl_stake_fixed_10"] == pytest.approx(49.0)


def test_pnl_when_the_selection_loses():
    index = _greyhound_index({"A": (1000, 2.0, 1), "B": (500, 4.0, 0), "C": (100, 6.0, 0)})
    rows = _by_entry(gh._calc_signals_for_race(_tf_row(["A", "B", "C"]), index))
    back, lay = rows["back"], rows["lay"]
    assert back["pnl_stake_ref"] == pytest.approx(-1.0)
    assert back["is_green"] is False
    # Liability 1 a odd 6 = stake de 1 / (6 - 1) = 0,2; o lucro é essa stake menos 2%.
    assert lay["stake_for_liability_ref"] == pytest.approx(0.2)
    assert lay["pnl_liability_ref"] == pytest.approx(0.196)
    assert lay["pnl_stake_ref"] == pytest.approx(0.98)
    assert lay["is_green"] is True


def test_lider_volume_total_uses_the_share_of_the_whole_race():
    # D não está no Top 3 do Timeform, mas o volume dele conta no total da corrida:
    # A tem 1000 de 2000 = 50%.
    index = _greyhound_index(
        {"A": (1000, 2.0, 1), "B": (500, 4.0, 0), "C": (100, 6.0, 0), "D": (400, 5.0, 0)}
    )
    tf_row = _tf_row(["A", "B", "C"])
    rows = gh._calc_signals_for_race(tf_row, index, rule="lider_volume_total", leader_share_min=0.5)
    assert rows[0]["back_target_name"] == "A"
    assert rows[0]["leader_volume_share_pct"] == 50.0
    assert gh._calc_signals_for_race(tf_row, index, rule="lider_volume_total", leader_share_min=0.6) == []


def test_forecast_odds_reranks_only_the_runners_found_on_betfair():
    index = _greyhound_index({"A": (300, 5.0, 0), "B": (900, 2.5, 1), "C": (500, 3.0, 0)})
    tf_row = {
        "track_key": TRACK,
        "race_iso": RACE,
        "forecast_items": [
            {"forecast_name_clean": "D", "forecast_odds": 1.5},  # não está na Betfair
            {"forecast_name_clean": "B", "forecast_odds": 2.0},
            {"forecast_name_clean": "C", "forecast_odds": 3.0},
            {"forecast_name_clean": "A", "forecast_odds": 4.0},
        ],
        "raw": {"track_name": "Romford"},
    }
    rows = gh._calc_signals_forecast_odds_for_race(tf_row, index, None, market="win")
    backs = [row for row in rows if row["entry_type"] == "back"]
    assert len(rows) == 6  # back e lay para cada um dos 3 galgos
    assert [(r["forecast_name_clean"], r["forecast_rank"]) for r in backs] == [("B", 1), ("C", 2), ("A", 3)]
    # value_ratio = BSP / odd do forecast
    assert [r["value_ratio"] for r in backs] == pytest.approx([1.25, 1.0, 1.25])


def test_horses_use_a_6_5_percent_commission():
    group = {
        name: ho.RunnerBF(name, name, vol, bsp, won)
        for name, (vol, bsp, won) in {
            "A": (1000, 2.0, 0), "B": (500, 4.0, 0), "C": (100, 6.0, 1)
        }.items()
    }
    rows = _by_entry(ho._calc_signals_for_race(_tf_row(["A", "B", "C"]), {(TRACK, RACE): group}))
    # Nos cavalos as colunas *_fixed_10 já usam stake 1 e liability 1.
    # Back: (6 - 1) x (1 - 0,065) = 4,675, gravado com 2 casas.
    assert rows["back"]["pnl_stake_fixed_10"] == pytest.approx(4.68)
    assert rows["lay"]["pnl_liability_fixed_10"] == pytest.approx(-1.0)
