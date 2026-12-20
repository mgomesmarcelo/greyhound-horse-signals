"""Filtros de estratégia que não dependem do Streamlit.

Compartilhados pelo dashboard (scripts/greyhounds/streamlit_app.py) e pelo gerador de dicas
diário (scripts/generate_daily_entries.py), para que os dois usem a mesma definição.
"""
import pandas as pd

# Formato ISO de race_time_iso (ex: 2025-09-06T17:25).
_RACE_TIME_ISO_FORMAT = "%Y-%m-%dT%H:%M"

# Nomes dos dias da semana como aparecem no filtro weekdays_ms das estratégias (segunda = 0).
WEEKDAY_NAMES = {"Seg": 0, "Ter": 1, "Qua": 2, "Qui": 3, "Sex": 4, "Sab": 5, "Dom": 6}


def compute_hour_bucket_series(series: pd.Series) -> pd.Series:
    """Retorna serie de buckets horarios (08:00-12:00, etc.) a partir de race_time_iso."""
    ts = pd.to_datetime(series, format=_RACE_TIME_ISO_FORMAT, errors="coerce")
    minutes = ts.dt.hour * 60 + ts.dt.minute
    bucket = pd.Series(index=series.index, dtype="object")
    bucket[(minutes >= 0) & (minutes <= 4 * 60 - 1)] = "00:00-03:59"
    bucket[(minutes >= 4 * 60) & (minutes <= 8 * 60 - 1)] = "04:00-07:59"
    bucket[(minutes >= 8 * 60) & (minutes <= 12 * 60)] = "08:00-12:00"
    bucket[(minutes >= 12 * 60 + 1) & (minutes <= 16 * 60)] = "12:01-16:00"
    bucket[(minutes >= 16 * 60 + 1) & (minutes <= 20 * 60)] = "16:01-20:00"
    bucket[(minutes >= 20 * 60 + 1)] = "20:01-23:59"
    return bucket
