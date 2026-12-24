"""Carregamento dos sinais e dos índices auxiliares (categoria da corrida e número de corredores)."""

from pathlib import Path
from typing import List, Tuple
import re

import pandas as pd
import streamlit as st
from dateutil import parser as date_parser

from src.greyhounds.config import settings
from src.greyhounds.utils.text import normalize_track_name


PROJECT_ROOT = Path(__file__).resolve().parents[3]


# Formato ISO para race_time_iso (ex: 2025-09-06T17:25 ou 2025-09-06T17:25:00).
_RACE_TIME_ISO_FORMAT = "%Y-%m-%dT%H:%M"

# Diretório base de dados greyhounds (derivado do script, sem hardcode de drive).
_SIGNALS_DATA_DIR = PROJECT_ROOT / "data" / "greyhounds"
_PROCESSED_SIGNALS_SUBDIR = _SIGNALS_DATA_DIR / "processed" / "signals"
_RAW_SIGNALS_SUBDIR = _SIGNALS_DATA_DIR / "signals"

_ESSENTIAL_SIGNALS_COLUMNS = ("market", "entry_type", "race_time_iso", "track_name", "category_token")


def _signals_basename(region: str, source_slug: str, market: str, rule_slug: str) -> str:
    """Retorna o nome base do arquivo de signals (sem extensao)."""
    return f"signals_{region.lower()}_{source_slug}_{market}_{rule_slug}"


def _resolve_signals_path(region: str, source_slug: str, market: str, rule_slug: str) -> Tuple[Path, str]:
    """
    Procura parquet em processed/signals e, se nao existir, csv em signals.
    Retorna (path, "parquet") ou (path, "csv").
    Levanta FileNotFoundError com mensagem clara se nenhum existir.
    """
    base = _signals_basename(region, source_slug, market, rule_slug)
    parquet_path = _PROCESSED_SIGNALS_SUBDIR / f"{base}.parquet"
    if parquet_path.exists():
        return (parquet_path, "parquet")
    csv_path = _RAW_SIGNALS_SUBDIR / f"{base}.csv"
    if csv_path.exists():
        return (csv_path, "csv")
    raise FileNotFoundError(
        f"Arquivo de signals nao encontrado: basename='{base}'. "
        f"Verificados: (1) {_PROCESSED_SIGNALS_SUBDIR!s} (parquet), (2) {_RAW_SIGNALS_SUBDIR!s} (csv)."
    )


@st.cache_data(show_spinner=False)
def load_signals_df(
    region: str,
    source_slug: str,
    market: str,
    rule_slug: str,
    signals_mtime: float = 0.0,
) -> pd.DataFrame:
    """
    Carrega o DataFrame de signals por (source, market, rule).
    Preferencia: parquet em data/greyhounds/processed/signals, fallback csv em data/greyhounds/signals.
    Levanta FileNotFoundError se nenhum arquivo existir.
    signals_mtime e usado apenas na chave de cache para invalidar quando o arquivo mudar.
    """
    del signals_mtime  # usado somente para a chave de cache
    path, fmt = _resolve_signals_path(region, source_slug, market, rule_slug)
    if fmt == "parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(
            path,
            encoding=settings.CSV_ENCODING,
            engine="python",
            on_bad_lines="skip",
        )
    for col in _ESSENTIAL_SIGNALS_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df


def _iter_result_paths(pattern: str) -> List[Path]:
    parquet_paths = sorted(settings.PROCESSED_RESULT_DIR.glob(f"{pattern}.parquet"))
    if parquet_paths:
        return parquet_paths
    return sorted(settings.RAW_RESULT_DIR.glob(f"{pattern}.csv"))


def _stat_signature(paths: List[Path]) -> Tuple[Tuple[str, float, str], ...]:
    signature: List[Tuple[str, float, str]] = []
    for path in paths:
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        signature.append((str(path), stat.st_mtime, path.suffix.lstrip(".").lower()))
    return tuple(signature)


@st.cache_data(show_spinner=False)
def _read_dataframe_cached(
    path_str: str,
    mtime: float,
    file_type: str,
    columns: Tuple[str, ...] | None = None,
) -> pd.DataFrame:
    del mtime  # usado apenas para chave de cache
    if file_type == "parquet":
        if columns is not None:
            return pd.read_parquet(path_str, columns=list(columns))
        return pd.read_parquet(path_str)

    read_kwargs: dict = {
        "encoding": settings.CSV_ENCODING,
        "engine": "python",
        "on_bad_lines": "skip",
    }
    if columns is not None:
        read_kwargs["usecols"] = list(columns)
    return pd.read_csv(path_str, **read_kwargs)


@st.cache_data(show_spinner=False)
def _cached_category_index(
    files_signature: Tuple[Tuple[str, float, str], ...],
) -> dict[tuple[str, str], dict[str, str]]:
    mapping: dict[tuple[str, str], dict[str, str]] = {}
    columns = ("menu_hint", "event_dt", "event_name")
    for path_str, mtime, file_type in files_signature:
        try:
            df_r = _read_dataframe_cached(path_str, mtime, file_type, columns)
        except Exception:
            continue
        df_r = df_r.dropna(subset=list(columns), how="any")
        if df_r.empty:
            continue
        df_r["track_key"] = df_r["menu_hint"].astype(str).map(_extract_track_from_menu_hint)
        df_r["race_iso"] = df_r["event_dt"].astype(str).map(_to_iso_yyyy_mm_dd_thh_mm)
        df_r["cat_letter"] = df_r["event_name"].astype(str).map(_extract_category_letter)
        df_r["cat_token"] = df_r["event_name"].astype(str).map(_extract_category_token)
        mask = (df_r["track_key"].astype(str) != "") & (df_r["race_iso"].astype(str) != "")
        df_r = df_r.loc[mask].drop_duplicates(subset=["track_key", "race_iso"], keep="first")
        if df_r.empty:
            continue
        keys = list(zip(df_r["track_key"].astype(str), df_r["race_iso"].astype(str)))
        values = [
            {"letter": str(a), "token": str(b)}
            for a, b in zip(df_r["cat_letter"], df_r["cat_token"])
        ]
        for k, v in zip(keys, values):
            if k not in mapping:
                mapping[k] = v
    return mapping


@st.cache_data(show_spinner=False)
def _cached_num_runners_index(
    files_signature: Tuple[Tuple[str, float, str], ...],
) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    columns = ("menu_hint", "event_dt")
    for path_str, mtime, file_type in files_signature:
        try:
            df_r = _read_dataframe_cached(path_str, mtime, file_type, columns)
        except Exception:
            continue
        if df_r.empty:
            continue
        df_r["track_key"] = df_r["menu_hint"].astype(str).map(_extract_track_from_menu_hint)
        df_r["race_iso"] = df_r["event_dt"].astype(str).map(_to_iso_yyyy_mm_dd_thh_mm)
        mask = (df_r["track_key"].astype(str) != "") & (df_r["race_iso"].astype(str) != "")
        df_r = df_r.loc[mask]
        grp = df_r.groupby(["track_key", "race_iso"]).size()
        counts.update(((str(k[0]), str(k[1])), int(v)) for k, v in grp.items())
    return counts


def _extract_track_from_menu_hint(menu_hint: str) -> str:
    text = menu_hint or ""
    m = re.match(r"^([A-Za-z\s]+?)(?:\s*\d|$)", text)
    base = m.group(1) if m else text
    return normalize_track_name(base)


def _to_iso_yyyy_mm_dd_thh_mm(value: str) -> str:
    try:
        dt = date_parser.parse(value, dayfirst=True)
        return dt.strftime("%Y-%m-%dT%H:%M")
    except (ValueError, TypeError, OverflowError):
        return ""


def _extract_category_letter(event_name: str) -> str:
    txt = str(event_name or "").strip()
    m = re.match(r"^([A-Za-z]+)", txt)
    token = m.group(1).upper() if m else ""
    return token[:1] if token else ""


def _extract_category_token(event_name: str) -> str:
    txt = str(event_name or "").strip()
    m = re.match(r"^([A-Za-z]+\d*)", txt)
    return m.group(1).upper() if m else ""


def _build_category_index() -> dict[tuple[str, str], dict[str, str]]:
    paths = _iter_result_paths("dwbfgreyhoundwin*")
    signature = _stat_signature(paths)
    return _cached_category_index(signature)


def _build_num_runners_index() -> dict[tuple[str, str], int]:
    """Conta corredores por corrida a partir dos CSVs WIN (linhas por evento)."""
    paths = _iter_result_paths("dwbfgreyhoundwin*")
    signature = _stat_signature(paths)
    return _cached_num_runners_index(signature)


def _get_signals_mtime(region: str, source: str, market: str, rule: str) -> float:
    try:
        path, _ = _resolve_signals_path(region, source, market, rule)
        return path.stat().st_mtime
    except FileNotFoundError:
        return 0.0
    except OSError:
        return 0.0


def load_signals(source: str = "top3", market: str = "win", rule: str = "terceiro_queda50") -> pd.DataFrame:
    parquet_path = settings.PROCESSED_SIGNALS_DIR / f"signals_{source}_{market}_{rule}.parquet"
    if parquet_path.exists():
        try:
            stat = parquet_path.stat()
            return _read_dataframe_cached(
                str(parquet_path),
                stat.st_mtime,
                "parquet",
                None,
            )
        except Exception:
            pass

    csv_path = settings.RAW_SIGNALS_DIR / f"signals_{source}_{market}_{rule}.csv"
    if csv_path.exists():
        try:
            stat = csv_path.stat()
            return _read_dataframe_cached(
                str(csv_path),
                stat.st_mtime,
                "csv",
                None,
            )
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_signals_enriched(
    region: str,
    source: str = "top3",
    market: str = "win",
    rule: str = "terceiro_queda50",
    signals_mtime: float = 0.0,
) -> pd.DataFrame:
    """
    Carrega os sinais e faz um enriquecimento pesado (num_runners, categoria, etc.)
    apenas uma vez, reaproveitando via cache entre interações do Streamlit.
    O parâmetro signals_mtime é usado apenas para invalidar o cache quando o
    arquivo de sinais for atualizado em disco.
    """
    df = load_signals_df(
        region=region,
        source_slug=source,
        market=market,
        rule_slug=rule,
        signals_mtime=signals_mtime,
    )
    if df.empty:
        return df

    # Colunas auxiliares de data/tempo
    if "date" in df.columns and "date_dt" not in df.columns:
        df["date_dt"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    if "race_time_iso" in df.columns and "race_ts" not in df.columns:
        df["race_ts"] = pd.to_datetime(df["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")

    # Chaves de corrida
    if "track_name" in df.columns and "race_time_iso" in df.columns:
        df["_key_track"] = df["track_name"].astype(str).map(normalize_track_name)
        df["_key_race"] = df["race_time_iso"].astype(str)

    if "_key_track" in df.columns and "_key_race" in df.columns:
        keys = list(zip(df["_key_track"].astype(str), df["_key_race"].astype(str)))
        keys_series = pd.Series(keys, index=df.index)

        # Enriquecimento: numero de corredores (fallback se ausente no parquet)
        if "num_runners" not in df.columns:
            num_index = _build_num_runners_index()
            df["num_runners"] = keys_series.map(num_index).astype("Int64")

        # Enriquecimento: categoria por corrida (A/B/D etc.) somente se faltar
        if ("category" not in df.columns) or ("category_token" not in df.columns):
            cat_index = _build_category_index()
            cat_letter = {k: v.get("letter", "") for k, v in cat_index.items()}
            cat_token = {k: v.get("token", "") for k, v in cat_index.items()}
            df["category"] = keys_series.map(cat_letter).fillna("").astype(str)
            df["category_token"] = keys_series.map(cat_token).fillna("").astype(str)

    return df
