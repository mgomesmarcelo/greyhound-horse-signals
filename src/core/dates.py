"""Datas e horários usados pelos scrapers de galgos e cavalos."""
from __future__ import annotations

from datetime import datetime


def today_str() -> str:
    """Data de hoje no formato AAAA-MM-DD."""
    return datetime.now().strftime("%Y-%m-%d")


def hhmm_to_today_iso(hhmm: str) -> str:
    """"14:23" -> "AAAA-MM-DDT14:23" com a data de hoje. Se não conseguir ler, devolve o momento atual."""
    try:
        hour, minute = [int(x) for x in hhmm.strip()[:5].split(":")]
        now = datetime.now()
        dt = datetime(now.year, now.month, now.day, hour, minute)
        return dt.isoformat(timespec="minutes")
    except (ValueError, TypeError, AttributeError):
        return datetime.now().isoformat(timespec="minutes")


def iso_to_hhmm(iso_str: str) -> str:
    """"AAAA-MM-DDTHH:MM[:SS]" -> "HH:MM". Se não conseguir ler, devolve ""."""
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%H:%M")
    except (ValueError, TypeError):
        return ""
