"""Normalização de nomes de cavalos e hipódromos: as funções comuns vêm de src/core/text.py."""
from __future__ import annotations

import re

from src.core.text import (
    NON_ALNUM_SPACE_RE,
    PARENTHESIS_CONTENT_RE,
    clean_runner_name,
    normalize_spaces,
    remove_apostrophes,
    strip_accents,
    strip_country_suffix,
)

__all__ = [
    "clean_horse_name",
    "normalize_track_name",
    "normalize_spaces",
    "remove_apostrophes",
    "strip_accents",
    "strip_country_suffix",
]


def clean_horse_name(raw_name: str) -> str:
    return clean_runner_name(raw_name)


def normalize_track_name(raw_name: str) -> str:
    name = raw_name or ""
    name = PARENTHESIS_CONTENT_RE.sub("", name)
    name = remove_apostrophes(name)
    name = strip_accents(name)
    name = re.sub(r"\bDowns\b", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\bRacecourse\b", "", name, flags=re.IGNORECASE)
    name = NON_ALNUM_SPACE_RE.sub(" ", name)
    name = normalize_spaces(name).title()
    return name
