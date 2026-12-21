"""Gravação de arquivos de dados (CSV e Parquet), compartilhada por galgos e cavalos."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from loguru import logger

from src.core.config import settings


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def upsert_row_by_keys(csv_path: Path, new_row: Dict[str, object], key_fields: List[str]) -> None:
    """Grava `new_row` no CSV, substituindo a linha que tiver os mesmos valores em `key_fields`."""
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path, encoding=settings.CSV_ENCODING)
            if not df.empty and all(k in df.columns for k in key_fields):
                mask = pd.Series([True] * len(df))
                for key in key_fields:
                    mask &= df[key].astype(str) == str(new_row.get(key, ""))
                if mask.any():
                    out_df = pd.concat([df[~mask], pd.DataFrame([new_row])], ignore_index=True)
                    out_df = out_df[list(new_row.keys())]
                    out_df.to_csv(csv_path, index=False, encoding=settings.CSV_ENCODING)
                    return
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            df.to_csv(csv_path, index=False, encoding=settings.CSV_ENCODING)
            return
        except Exception as exc:
            logger.warning("Não foi possível ler {}; o arquivo será recriado só com a nova linha: {}", csv_path, exc)
    pd.DataFrame([new_row]).to_csv(csv_path, index=False, encoding=settings.CSV_ENCODING)


def write_dataframe_snapshots(
    df: pd.DataFrame,
    raw_path: Path,
    parquet_path: Path,
    *,
    encoding: str | None = None,
    parquet_compression: Optional[str] = "snappy",
) -> None:
    """Grava o DataFrame como CSV (cópia bruta) e como Parquet (processado)."""
    if encoding is None:
        encoding = settings.CSV_ENCODING
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False, encoding=encoding)
    df.to_parquet(parquet_path, index=False, compression=parquet_compression)
