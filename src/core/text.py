"""Normalização de texto usada por galgos e cavalos.

Os nomes de corredores e pistas vêm escritos de jeitos diferentes em cada fonte (Timeform, Betfair,
Sporting Life). Estas funções tiram acentos, apóstrofos, sufixo de país e pontuação para que os
nomes possam ser casados entre as fontes. A normalização de nomes de pista é específica de cada
esporte e fica em src/<esporte>/utils/text.py.
"""
from __future__ import annotations

import re
import unicodedata

COUNTRY_SUFFIX_RE = re.compile(r"\s*\(([A-Z]{2,3})\)\s*$")
APOSTROPHES_RE = re.compile(r"[\u2019\u2018\']+")
NON_ALNUM_SPACE_RE = re.compile(r"[^0-9A-Za-z\s]+")
WHITESPACE_RE = re.compile(r"\s+")
PARENTHESIS_CONTENT_RE = re.compile(r"\s*\([^\)]*\)")


def normalize_spaces(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def strip_country_suffix(text: str) -> str:
    return COUNTRY_SUFFIX_RE.sub("", text)


def remove_apostrophes(text: str) -> str:
    return APOSTROPHES_RE.sub("", text)


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def clean_runner_name(raw_name: str) -> str:
    """Nome do galgo ou do cavalo pronto para casar fontes: sem país, acentos, apóstrofos e
    pontuação, em Title Case. Ex.: "O'Brien's Dog (IRE)" -> "Obriens Dog"."""
    name = strip_country_suffix(raw_name or "")
    name = normalize_spaces(name)
    name = remove_apostrophes(name)
    name = strip_accents(name)
    name = NON_ALNUM_SPACE_RE.sub(" ", name)
    name = normalize_spaces(name)
    return name.title()
