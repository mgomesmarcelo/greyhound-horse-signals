"""Carregamento dos sinais e dos índices auxiliares (categoria da corrida e número de corredores)."""

import hashlib
import pickle
from pathlib import Path
from typing import List, Tuple
import re

import pandas as pd
import streamlit as st

from src.horses.config import settings
from src.horses.utils.text import normalize_track_name
from src.horses.analysis.signals import _extract_track_from_menu_hint, _signals_raw_path, _signals_snapshot_path, _to_iso_series


_RACE_TIME_ISO_FORMAT = "%Y-%m-%dT%H:%M"


def _iter_result_paths(pattern: str) -> List[Path]:
    """Preferencialmente parquets em processed/Result, senao Result (parquet ou csv)."""
    parquet_processed = sorted(settings.PROCESSED_RESULT_DIR.glob(f"{pattern}.parquet"))
    if parquet_processed:
        return parquet_processed
    parquet_raw = sorted(settings.RAW_RESULT_DIR.glob(f"{pattern}.parquet"))
    if parquet_raw:
        return parquet_raw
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


def _cache_dir() -> Path:
    """Diretorio para cache em disco (indices category/num_runners)."""
    d = Path(settings.PROCESSED_DIR) / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get_result_signature_cached() -> Tuple[Tuple[str, float, str], ...]:
    """Assinatura dos ficheiros de resultado (uma vez por run, reutilizada)."""
    key = "_result_signature"
    if key not in st.session_state:
        paths = _iter_result_paths("dwbfprices*win*")
        st.session_state[key] = _stat_signature(paths)
    return st.session_state[key]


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
        df_r["race_iso"] = _to_iso_series(df_r["event_dt"].astype(str))
        df_r["cat_letter"] = df_r["event_name"].astype(str).map(_extract_category_letter)
        df_r["cat_token"] = df_r["event_name"].astype(str).map(_extract_category_token)
        for _, r in df_r.iterrows():
            key = (str(r["track_key"]), str(r["race_iso"]))
            if not key[0] or not key[1]:
                continue
            if key not in mapping:
                mapping[key] = {
                    "letter": str(r.get("cat_letter", "")),
                    "token": str(r.get("cat_token", "")),
                }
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
        df_r["race_iso"] = _to_iso_series(df_r["event_dt"].astype(str))
        grp = df_r.groupby(["track_key", "race_iso"], dropna=False).size()
        for (tk, ri), n in grp.items():
            if isinstance(tk, str) and tk and isinstance(ri, str) and ri:
                counts[(tk, ri)] = int(n)
    return counts


def _build_category_index() -> dict[tuple[str, str], dict[str, str]]:
    """Indice (track_key, race_iso) -> {letter, token}. Usa cache em disco por assinatura dos ficheiros."""
    signature = _get_result_signature_cached()
    cache_key = hashlib.md5(str(signature).encode()).hexdigest()
    cache_path = _cache_dir() / f"horses_category_index_{cache_key}.pkl"
    try:
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                stored = pickle.load(f)
            if stored.get("signature") == signature:
                return stored.get("data") or {}
    except Exception:
        pass
    result = _cached_category_index(signature)
    try:
        with open(cache_path, "wb") as f:
            pickle.dump({"signature": signature, "data": result}, f)
    except Exception:
        pass
    return result


def _build_num_runners_index() -> dict[tuple[str, str], int]:
    """Indice (track_key, race_iso) -> num_runners. Usa cache em disco por assinatura dos ficheiros."""
    signature = _get_result_signature_cached()
    cache_key = hashlib.md5(str(signature).encode()).hexdigest()
    cache_path = _cache_dir() / f"horses_num_runners_index_{cache_key}.pkl"
    try:
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                stored = pickle.load(f)
            if stored.get("signature") == signature:
                return stored.get("data") or {}
    except Exception:
        pass
    result = _cached_num_runners_index(signature)
    try:
        with open(cache_path, "wb") as f:
            pickle.dump({"signature": signature, "data": result}, f)
    except Exception:
        pass
    return result


def _classify_category_from_event_name(event_name: str) -> tuple[str, str]:
    """
    Classificacao especifica para corridas de cavalos.
    Retorna (letter, token) onde:
    - token e uma categoria canonica detalhada (ex.: 'G1','LISTED','HCP_CHS','NOV_HRD','MDN','NURSERY','COND','STKS','NHF','CHS','HRD','OTHER')
    - letter e um rotulo compacto para UI (ex.: 'G','L','H','N','M','Y','C','S','F','C','R','O')
    """
    txt = str(event_name or "").strip()
    # remove distancia inicial (1m6f, 7f, 2m, 2m4f, etc.)
    txt_wo_dist = re.sub(r"^\s*\d+(?:m\d+f|m|f)\s+", "", txt, flags=re.IGNORECASE)
    s = txt_wo_dist.lower()

    def _result(token: str) -> tuple[str, str]:
        letter_map = {
            "G1": "G", "G2": "G", "G3": "G",
            "LISTED": "L",
            "HCP": "H", "HCP_CHS": "H", "HCP_HRD": "H",
            "NOV": "N", "NOV_CHS": "N", "NOV_HRD": "N",
            "MDN": "M",
            "NURSERY": "Y",
            "COND": "C",
            "STKS": "S",
            "NHF": "F",
            "CHS": "C",
            "HRD": "R",
            "OTHER": "O",
        }
        return (letter_map.get(token, "O"), token)

    # 1) Group races
    m = re.search(r"\bgroup\s*(1|2|3)\b", s)
    if m:
        return _result(f"G{m.group(1)}")
    m = re.search(r"\bg([123])\b", s)
    if m:
        return _result(f"G{m.group(1)}")

    # 2) Listed
    if re.search(r"\blisted\b", s):
        return _result("LISTED")

    # 3) National Hunt Flat (Bumper)
    if re.search(r"\b(nhf|inhf|bumper)\b", s):
        return _result("NHF")

    # 4) Jumps indicators
    has_chs = bool(re.search(r"\b(chase|chases|chs)\b", s))
    has_hrd = bool(re.search(r"\b(hurdle|hurdles|hrd|hdl)\b", s))

    # 5) Handicap
    if re.search(r"\b(handicap|hcap|hcp)\b", s):
        if has_chs:
            return _result("HCP_CHS")
        if has_hrd:
            return _result("HCP_HRD")
        return _result("HCP")

    # 6) Novice
    if re.search(r"\bnov(?:ice)?\b", s):
        if has_chs:
            return _result("NOV_CHS")
        if has_hrd:
            return _result("NOV_HRD")
        return _result("NOV")

    # 7) Maiden
    if re.search(r"\b(maiden|mdn)\b", s):
        return _result("MDN")

    # 8) Nursery (2yo Handicap)
    if re.search(r"\bnursery\b", s):
        return _result("NURSERY")

    # 9) Conditions
    if re.search(r"\b(conditions|cond)\b", s):
        return _result("COND")

    # 10) Stakes (se nao capturado por Listed/Group)
    if re.search(r"\b(stakes|stks)\b", s):
        return _result("STKS")

    # 11) Puro indicador de jumps sem outras classes
    if has_chs:
        return _result("CHS")
    if has_hrd:
        return _result("HRD")

    return _result("OTHER")


def _extract_category_letter(event_name: str) -> str:
    letter, _ = _classify_category_from_event_name(event_name)
    return letter


def _extract_category_token(event_name: str) -> str:
    _, token = _classify_category_from_event_name(event_name)
    return token


def _get_signals_mtime(source: str, market: str, rule: str, provider: str) -> float:
    parquet_path = _signals_snapshot_path(source=source, market=market, rule=rule, provider=provider)
    if parquet_path.exists():
        try:
            return parquet_path.stat().st_mtime
        except OSError:
            return 0.0
    csv_path = _signals_raw_path(source=source, market=market, rule=rule, provider=provider)
    if csv_path.exists():
        try:
            return csv_path.stat().st_mtime
        except OSError:
            return 0.0
    return 0.0


@st.cache_data(show_spinner=False)
def load_signals(
    source: str = "top3",
    market: str = "win",
    rule: str = "terceiro_queda50",
    provider: str = "timeform",
    signals_mtime: float = 0.0,
) -> pd.DataFrame:
    """
    Carrega sinais (parquet preferencial, CSV legado como fallback) com cache dependente de mtime.
    """
    del signals_mtime  # usado apenas na chave de cache
    parquet_path = _signals_snapshot_path(source=source, market=market, rule=rule, provider=provider)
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

    csv_path = _signals_raw_path(source=source, market=market, rule=rule, provider=provider)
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


def _signals_enriched_prebuilt_path(source: str, market: str, rule: str, provider: str) -> Path:
    """Path do parquet pre-enriquecido: data/horses/processed/signals_enriched/<provider>/signals_<source>_<market>_<rule>.parquet."""
    filename = f"signals_{source}_{market}_{rule}.parquet"
    return settings.DATA_DIR / "processed" / "signals_enriched" / provider / filename


@st.cache_data(show_spinner=False)
def _try_load_signals_enriched_prebuilt(
    source: str,
    market: str,
    rule: str,
    provider: str,
    prebuilt_mtime: float = 0.0,
) -> tuple[pd.DataFrame, bool]:
    """
    Tenta carregar o parquet pre-enriquecido. Retorna (df, True) se existir e for valido, senao (vazio, False).
    """
    del prebuilt_mtime
    path = _signals_enriched_prebuilt_path(source=source, market=market, rule=rule, provider=provider)
    if not path.exists():
        return pd.DataFrame(), False
    try:
        stat = path.stat()
        df = _read_dataframe_cached(str(path), stat.st_mtime, "parquet", None)
        if df is None or df.empty:
            return pd.DataFrame(), False
        df = df.copy()
        if "rule" not in df.columns:
            df["rule"] = rule
        if "track_key" in df.columns and "_key_track" not in df.columns:
            df["_key_track"] = df["track_key"].astype(str)
        if "race_iso" in df.columns and "_key_race" not in df.columns:
            df["_key_race"] = df["race_iso"].astype(str)
        return df, True
    except Exception:
        return pd.DataFrame(), False


@st.cache_data(show_spinner=False)
def load_signals_enriched(
    source: str,
    market: str,
    rule: str,
    provider: str,
    signals_mtime: float = 0.0,
) -> pd.DataFrame:
    """
    Carrega um único arquivo de sinais (por provider/source/market/rule) e aplica
    enriquecimento básico. Tenta primeiro signals_enriched; se nao existir, usa load_signals + enriquecimento em runtime.
    Filtragem por entry_type deve ser feita no front.
    """
    prebuilt_path = _signals_enriched_prebuilt_path(source=source, market=market, rule=rule, provider=provider)
    prebuilt_mtime = prebuilt_path.stat().st_mtime if prebuilt_path.exists() else 0.0
    df_prebuilt, from_prebuilt = _try_load_signals_enriched_prebuilt(
        source=source, market=market, rule=rule, provider=provider, prebuilt_mtime=prebuilt_mtime
    )
    if from_prebuilt and not df_prebuilt.empty:
        return df_prebuilt, True

    part_mtime = _get_signals_mtime(source, market, rule, provider)
    df = load_signals(
        source=source,
        market=market,
        rule=rule,
        provider=provider,
        signals_mtime=part_mtime or signals_mtime,
    )
    if df is None or df.empty:
        return pd.DataFrame(), False

    df = df.copy()
    df["rule"] = rule
    if "date" in df.columns and "date_dt" not in df.columns:
        df["date_dt"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    if "race_time_iso" in df.columns and "race_ts" not in df.columns:
        df["race_ts"] = pd.to_datetime(df["race_time_iso"], format=_RACE_TIME_ISO_FORMAT, errors="coerce")
    if "track_name" in df.columns and "race_time_iso" in df.columns:
        df["_key_track"] = df["track_name"].astype(str).map(normalize_track_name)
        df["_key_race"] = df["race_time_iso"].astype(str)

    if "_key_track" in df.columns and "_key_race" in df.columns:
        keys = list(zip(df["_key_track"].astype(str), df["_key_race"].astype(str)))
        keys_series = pd.Series(keys, index=df.index)

        if "num_runners" not in df.columns:
            num_index = _build_num_runners_index()
            df["num_runners"] = keys_series.map(lambda k: num_index.get(k, pd.NA))
            if df["num_runners"].dtype == "object":
                df["num_runners"] = pd.to_numeric(df["num_runners"], errors="coerce")

        if ("category" not in df.columns) or ("category_token" not in df.columns):
            cat_index = _build_category_index()
            cat_letter = {k: (v or {}).get("letter", "") for k, v in cat_index.items()}
            cat_token = {k: (v or {}).get("token", "") for k, v in cat_index.items()}
            df["category"] = keys_series.map(lambda k: cat_letter.get(k, "")).fillna("").astype(str)
            df["category_token"] = keys_series.map(lambda k: cat_token.get(k, "")).fillna("").astype(str)

    return df, False
