from __future__ import annotations

import re
from datetime import date, datetime, timezone
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


MARKET_DATA_COLUMNS = (
    "symbol",
    "exchange",
    "trading_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "source",
    "ingestion_timestamp",
)

PRICE_COLUMNS = ("open", "high", "low", "close")


class MarketDataValidationError(ValueError):
    """Raised when rows do not satisfy the canonical daily market-data contract."""


def validate_market_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and type canonical daily OHLCV records without repairing rows."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Market data must be provided as a pandas DataFrame")
    if data.empty:
        raise MarketDataValidationError("Market data must contain at least one record")

    missing_columns = [column for column in MARKET_DATA_COLUMNS if column not in data]
    if missing_columns:
        raise MarketDataValidationError(
            f"Missing required market-data columns: {', '.join(missing_columns)}"
        )

    unexpected_columns = [column for column in data.columns if column not in MARKET_DATA_COLUMNS]
    if unexpected_columns:
        raise MarketDataValidationError(
            f"Unexpected market-data columns: {', '.join(map(str, unexpected_columns))}"
        )

    result = data.loc[:, list(MARKET_DATA_COLUMNS)].copy()

    null_columns = result.columns[result.isna().any()].tolist()
    if null_columns:
        raise MarketDataValidationError(
            f"Missing values in market-data columns: {', '.join(null_columns)}"
        )

    for column in ("symbol", "exchange", "source"):
        if not result[column].map(lambda value: isinstance(value, str)).all():
            raise MarketDataValidationError(f"{column} values must be strings")
        if result[column].str.strip().eq("").any():
            raise MarketDataValidationError(f"{column} values must not be empty")
        result[column] = result[column].astype("string")

    try:
        trading_dates = pd.to_datetime(
            result["trading_date"],
            errors="coerce",
            format="mixed",
        )
    except (TypeError, ValueError) as exc:
        raise MarketDataValidationError("Invalid trading_date values") from exc
    if trading_dates.isna().any():
        raise MarketDataValidationError("Invalid trading_date values")
    if not trading_dates.eq(trading_dates.dt.normalize()).all():
        raise MarketDataValidationError("trading_date values must represent dates, not times")
    result["trading_date"] = trading_dates.dt.normalize().astype("datetime64[ns]")

    try:
        ingestion_times = pd.to_datetime(
            result["ingestion_timestamp"],
            errors="coerce",
            utc=True,
            format="mixed",
        )
    except (TypeError, ValueError) as exc:
        raise MarketDataValidationError("Invalid ingestion_timestamp values") from exc
    if ingestion_times.isna().any():
        raise MarketDataValidationError("Invalid ingestion_timestamp values")
    result["ingestion_timestamp"] = ingestion_times.astype("datetime64[ns, UTC]")

    for column in (*PRICE_COLUMNS, "volume"):
        try:
            numeric_values = pd.to_numeric(result[column], errors="coerce")
        except (TypeError, ValueError) as exc:
            raise MarketDataValidationError(
                f"{column} values must be numeric"
            ) from exc
        if numeric_values.isna().any() or not np.isfinite(numeric_values).all():
            raise MarketDataValidationError(
                f"{column} values must be finite numeric values"
            )
        result[column] = numeric_values.astype("float64")

    if (result.loc[:, list(PRICE_COLUMNS)] < 0).any().any():
        raise MarketDataValidationError("OHLC prices must not be negative")
    if (result["volume"] < 0).any():
        raise MarketDataValidationError("Volume must not be negative")
    if not result["volume"].mod(1).eq(0).all():
        raise MarketDataValidationError("Volume values must be whole numbers")
    result["volume"] = result["volume"].astype("int64")

    invalid_ohlc = (
        (result["high"] < result[["open", "low", "close"]].max(axis=1))
        | (result["low"] > result[["open", "high", "close"]].min(axis=1))
    )
    if invalid_ohlc.any():
        raise MarketDataValidationError(
            "Invalid OHLC relationship: high must be the maximum and low the minimum"
        )

    duplicate_key = ["exchange", "symbol", "trading_date"]
    duplicate_records = result.duplicated(duplicate_key, keep=False)
    if duplicate_records.any():
        duplicated = result.loc[
            duplicate_records, duplicate_key
        ].drop_duplicates()
        examples = ", ".join(
            f"{row.exchange}:{row.symbol} on {row.trading_date.date().isoformat()}"
            for row in duplicated.itertuples(index=False)
        )
        raise MarketDataValidationError(
            f"Duplicate exchange/symbol/trading_date records: {examples}"
        )

    return result.loc[:, list(MARKET_DATA_COLUMNS)]


def canonicalize_bhavcopy(
    source_data: pd.DataFrame,
    *,
    source: str = "yfinance",
    exchange: str = "NSE",
    ingestion_timestamp: datetime | str | None = None,
) -> pd.DataFrame:
    """Map the existing S1 bhavcopy columns to the canonical OHLCV contract."""
    date_column = "trading_date" if "trading_date" in source_data else "date"
    source_columns = ("symbol", date_column, *PRICE_COLUMNS, "volume")
    missing = [column for column in source_columns if column not in source_data]
    if missing:
        raise MarketDataValidationError(
            f"Bhavcopy is missing required columns: {', '.join(missing)}"
        )

    timestamp = ingestion_timestamp or datetime.now(timezone.utc)
    canonical = pd.DataFrame(
        {
            "symbol": source_data["symbol"],
            "exchange": exchange,
            "trading_date": source_data[date_column],
            "open": source_data["open"],
            "high": source_data["high"],
            "low": source_data["low"],
            "close": source_data["close"],
            "volume": source_data["volume"],
            "source": source,
            "ingestion_timestamp": timestamp,
        }
    )
    # Round all four alike; rounding only some creates false high/low breaches.
    canonical[list(PRICE_COLUMNS)] = canonical[list(PRICE_COLUMNS)].astype(float).round(2)
    return validate_market_data(canonical)


class ParquetMarketDataStore:
    """Keep immutable source snapshots separate from validated canonical data."""

    def __init__(self, root: str | Path = "data/market_data"):
        self.root = Path(root)
        self.raw_root = self.root / "raw"
        self.normalized_root = self.root / "normalized"

    def write_source(
        self,
        data: pd.DataFrame,
        *,
        source: str,
        trading_date: date | str,
    ) -> Path:
        destination = self._source_destination(source, trading_date)
        self._write_parquet(data, destination)
        return destination

    def write_normalized(self, data: pd.DataFrame) -> Path:
        validated = validate_market_data(data)
        destination = self._normalized_destination(validated)
        self._write_parquet(validated, destination)
        return destination

    def ingest_bhavcopy(
        self,
        source_data: pd.DataFrame,
        *,
        trading_date: date | str,
        source: str = "yfinance",
        exchange: str = "NSE",
        ingestion_timestamp: datetime | str | None = None,
    ) -> tuple[Path, Path]:
        """Persist the original S1 frame and its validated canonical equivalent."""
        day = self._date_string(trading_date)
        canonical = canonicalize_bhavcopy(
            source_data,
            source=source,
            exchange=exchange,
            ingestion_timestamp=ingestion_timestamp,
        )
        expected_date = pd.Timestamp(day)
        if not canonical["trading_date"].eq(expected_date).all():
            raise MarketDataValidationError(
                f"Bhavcopy records do not all match requested trading date {day}"
            )

        raw_path = self._source_destination(source, day)
        normalized_path = self._normalized_destination(canonical)
        existing_partitions = [
            path for path in (raw_path, normalized_path) if path.exists()
        ]
        if existing_partitions:
            paths = ", ".join(str(path) for path in existing_partitions)
            raise FileExistsError(f"Market-data partition already exists: {paths}")

        self._write_parquet(source_data, raw_path)
        self._write_parquet(canonical, normalized_path)
        return raw_path, normalized_path

    def read_normalized_range(
        self,
        start_date: date | str,
        end_date: date | str,
        *,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        """Read validated canonical partitions for an inclusive date range."""
        start = pd.Timestamp(self._date_string(start_date))
        end = pd.Timestamp(self._date_string(end_date))
        if end < start:
            raise ValueError(
                f"Invalid normalized market-data range: end date {end.date()} "
                f"is before start date {start.date()}"
            )

        frames = []
        for partition in sorted(self.normalized_root.glob("trading_date=*/data.parquet")):
            partition_name = partition.parent.name
            partition_date_text = partition_name.removeprefix("trading_date=")
            try:
                partition_date = pd.Timestamp(
                    self._date_string(partition_date_text)
                )
            except ValueError as exc:
                raise MarketDataValidationError(
                    f"Invalid normalized partition date: {partition}"
                ) from exc
            if start <= partition_date <= end:
                frame = pd.read_parquet(partition)
                frames.append(validate_market_data(frame))

        if not frames:
            raise FileNotFoundError(
                "Canonical normalized market data is missing for "
                f"{start.date().isoformat()} through {end.date().isoformat()} "
                f"under {self.normalized_root}"
            )

        result = pd.concat(frames, ignore_index=True)
        if symbols is not None:
            result = result[result["symbol"].isin(symbols)].copy()
        if result.empty:
            requested = ", ".join(symbols) if symbols else "all symbols"
            raise FileNotFoundError(
                "Canonical normalized market data does not contain "
                f"{requested} for {start.date().isoformat()} through "
                f"{end.date().isoformat()}"
            )
        return result.sort_values(["symbol", "trading_date"]).reset_index(drop=True)

    def _source_destination(
        self,
        source: str,
        trading_date: date | str,
    ) -> Path:
        source_name = self._safe_source_name(source)
        day = self._date_string(trading_date)
        return (
            self.raw_root
            / f"source={source_name}"
            / f"trading_date={day}"
            / "data.parquet"
        )

    def _normalized_destination(self, validated: pd.DataFrame) -> Path:
        dates = validated["trading_date"].dt.strftime("%Y-%m-%d").unique()
        if len(dates) != 1:
            raise MarketDataValidationError(
                "A normalized Parquet partition must contain exactly one trading date"
            )
        return self.normalized_root / f"trading_date={dates[0]}" / "data.parquet"

    @staticmethod
    def _write_parquet(data: pd.DataFrame, destination: Path) -> None:
        if destination.exists():
            raise FileExistsError(
                f"Market-data partition already exists: {destination}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)

            data.to_parquet(temporary_path, index=False)
            try:
                os.link(temporary_path, destination)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"Market-data partition already exists: {destination}"
                ) from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _safe_source_name(source: str) -> str:
        if not source or not re.fullmatch(r"[A-Za-z0-9_-]+", source):
            raise ValueError("source must contain only letters, numbers, '_' or '-'")
        return source

    @staticmethod
    def _date_string(value: date | str) -> str:
        try:
            if isinstance(value, str):
                return date.fromisoformat(value).isoformat()
            if isinstance(value, date) and not isinstance(value, datetime):
                return value.isoformat()
            raise ValueError("trading_date must be an ISO date or date object")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid trading date: {value!r}") from exc
