"""Funções auxiliares de src/core: faixa horária, datas, nomes de corredores e gravação de CSV."""
import re
from datetime import datetime

import pandas as pd
import pytest

from src.core.dates import hhmm_to_today_iso, iso_to_hhmm
from src.core.files import upsert_row_by_keys
from src.core.strategy_filters import compute_hour_bucket_series
from src.core.text import clean_runner_name


def test_hour_bucket_boundaries():
    times = {
        "00:00": "00:00-03:59",
        "03:59": "00:00-03:59",
        "04:00": "04:00-07:59",
        "08:00": "08:00-12:00",
        "12:00": "08:00-12:00",
        "12:01": "12:01-16:00",
        "16:00": "12:01-16:00",
        "16:01": "16:01-20:00",
        "20:01": "20:01-23:59",
        "23:59": "20:01-23:59",
    }
    series = pd.Series([f"2026-06-20T{hhmm}" for hhmm in times] + ["sem hora"])
    buckets = compute_hour_bucket_series(series)
    assert buckets.iloc[:-1].tolist() == list(times.values())
    assert pd.isna(buckets.iloc[-1])


def test_dates():
    assert iso_to_hhmm("2026-06-20T19:30") == "19:30"
    assert iso_to_hhmm("2026-06-20T19:30:45") == "19:30"
    assert iso_to_hhmm("sem data") == ""
    assert iso_to_hhmm(None) == ""
    assert hhmm_to_today_iso("14:23") == datetime.now().strftime("%Y-%m-%d") + "T14:23"
    # Sem hora válida, devolve o momento atual no mesmo formato.
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", hhmm_to_today_iso("sem hora"))


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("O'Brien's Dog (IRE)", "Obriens Dog"),
        ("  José   Pérez  ", "Jose Perez"),
        ("Mr. Big-Shot", "Mr Big Shot"),
        (None, ""),
    ],
)
def test_clean_runner_name(raw, expected):
    assert clean_runner_name(raw) == expected


def test_upsert_row_by_keys_replaces_the_row_with_the_same_keys(tmp_path):
    path = tmp_path / "rows.csv"
    keys = ["date", "track"]
    upsert_row_by_keys(path, {"date": "2026-06-20", "track": "Romford", "n": 1}, keys)
    upsert_row_by_keys(path, {"date": "2026-06-20", "track": "Hove", "n": 2}, keys)
    upsert_row_by_keys(path, {"date": "2026-06-20", "track": "Romford", "n": 3}, keys)
    # A linha substituída vai para o fim do arquivo.
    assert pd.read_csv(path, encoding="utf-8-sig").to_dict("records") == [
        {"date": "2026-06-20", "track": "Hove", "n": 2},
        {"date": "2026-06-20", "track": "Romford", "n": 3},
    ]
