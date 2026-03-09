from __future__ import annotations

import io
from typing import Tuple, Union

import pandas as pd

from utils.logger import setup_logger

logger = setup_logger(__name__)


def auto_detect_timestamp(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        if df[col].dtype == "object" or "datetime" in str(df[col].dtype):
            try:
                parsed = pd.to_datetime(df[col], format="mixed")
                if parsed.notna().sum() > len(df) * 0.5:
                    logger.info(f"Detected timestamp column: '{col}'")
                    return col
            except (ValueError, TypeError):
                continue
    # Check column names as fallback
    for col in df.columns:
        if any(kw in col.lower() for kw in ["time", "date", "timestamp"]):
            try:
                pd.to_datetime(df[col], format="mixed")
                logger.info(f"Detected timestamp column by name: '{col}'")
                return col
            except (ValueError, TypeError):
                continue
    return None


def load_csv(file: Union[str, io.BytesIO]) -> Tuple[pd.DataFrame, str]:
    df = pd.read_csv(file, skipinitialspace=True)

    # Drop unnamed or fully-empty columns (handles trailing commas)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.dropna(axis=1, how="all")

    # Strip whitespace from column names
    df.columns = df.columns.str.strip()

    timestamp_col = auto_detect_timestamp(df)
    if timestamp_col is None:
        raise ValueError(
            "Could not auto-detect a timestamp column. "
            "Ensure your CSV has a parseable datetime column."
        )

    df[timestamp_col] = pd.to_datetime(df[timestamp_col], format="mixed")
    df = df.sort_values(timestamp_col).reset_index(drop=True)

    logger.info(
        f"Loaded CSV: {len(df)} rows, {len(df.columns)} columns, "
        f"timestamp='{timestamp_col}'"
    )
    return df, timestamp_col
