from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest
from pandas.api.types import is_datetime64_any_dtype

from vegapunk.market_data import (
    MARKET_DATA_COLUMNS,
    MarketDataValidationError,
    ParquetMarketDataStore,
    canonicalize_bhavcopy,
    validate_market_data,
)


def _mock_yahoo_download(
    two_dates=False,
    invalidate=False,
):
    dates = ["2026-12-18", "2026-12-19"] if two_dates else ["2026-12-18"]
    frames = {}
    for symbol in ("RELIANCE.NS", "TCS.NS"):
        rows = []
        for offset, date_string in enumerate(dates):
            base = 100.0 + offset
            rows.append(
                {
                    "Open": base,
                    "High": base + (3.0 if not invalidate else -5.0),
                    "Low": base - 5.0,
                    "Close": base + 2.0,
                    "Volume": 1000 + offset,
                }
            )
        frames[symbol] = pd.DataFrame(
            rows,
            index=pd.to_datetime(dates),
        )
    return pd.concat(frames, axis=1)


def test_daily_bhavcopy_downloader_ingests_legacy_and_canonical_data(
    tmp_path, monkeypatch
):
    from satellites.s1_universe import bhavcopy_downloader

    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    store = ParquetMarketDataStore(tmp_path / "market")
    monkeypatch.setattr(bhavcopy_downloader, "RAW_DIR", legacy_root)
    monkeypatch.setattr(bhavcopy_downloader, "MARKET_DATA_STORE", store)
    monkeypatch.setattr(
        bhavcopy_downloader,
        "get_nse_universe_symbols",
        lambda: ["RELIANCE.NS", "TCS.NS"],
    )
    monkeypatch.setattr(
        bhavcopy_downloader.yf,
        "download",
        lambda **kwargs: _mock_yahoo_download(),
    )

    result = bhavcopy_downloader.download_bulk_history(
        date(2026, 12, 18),
        days=30,
    )

    assert set(result) == {"2026-12-18"}
    legacy_path = legacy_root / "bhavcopy_2026-12-18.parquet"
    assert legacy_path.exists()
    raw = pd.read_parquet(
        tmp_path
        / "market"
        / "raw"
        / "source=yfinance"
        / "trading_date=2026-12-18"
        / "data.parquet"
    )
    normalized = pd.read_parquet(
        tmp_path
        / "market"
        / "normalized"
        / "trading_date=2026-12-18"
        / "data.parquet"
    )
    assert "traded_value_cr" in raw.columns
    assert tuple(normalized.columns) == MARKET_DATA_COLUMNS
    assert set(normalized["source"]) == {"yfinance"}
    assert set(normalized["exchange"]) == {"NSE"}


def test_historical_downloader_ingests_each_date_separately(
    tmp_path, monkeypatch
):
    from satellites.s1_universe import historical_downloader

    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    store = ParquetMarketDataStore(tmp_path / "market")
    monkeypatch.setattr(historical_downloader, "RAW_DIR", legacy_root)
    monkeypatch.setattr(historical_downloader, "MARKET_DATA_STORE", store)
    monkeypatch.setattr(
        historical_downloader,
        "_local_path",
        lambda trading_date: legacy_root
        / f"bhavcopy_{trading_date.isoformat()}.parquet",
    )
    monkeypatch.setattr(
        historical_downloader.yf,
        "download",
        lambda **kwargs: _mock_yahoo_download(two_dates=True),
    )

    saved = historical_downloader.download_year_chunk(
        ["RELIANCE.NS", "TCS.NS"],
        "2026-12-18",
        "2026-12-20",
    )

    assert saved == 2
    for trading_date in ("2026-12-18", "2026-12-19"):
        raw_path = (
            tmp_path
            / "market"
            / "raw"
            / "source=yfinance"
            / f"trading_date={trading_date}"
            / "data.parquet"
        )
        normalized_path = (
            tmp_path
            / "market"
            / "normalized"
            / f"trading_date={trading_date}"
            / "data.parquet"
        )
        assert raw_path.exists()
        assert normalized_path.exists()
        raw = pd.read_parquet(raw_path)
        normalized = pd.read_parquet(normalized_path)
        assert "traded_value_cr" in raw.columns
        assert tuple(normalized.columns) == MARKET_DATA_COLUMNS
        validate_market_data(normalized)


def test_daily_downloader_rejects_invalid_download_without_writing_partitions(
    tmp_path, monkeypatch
):
    from satellites.s1_universe import bhavcopy_downloader

    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    root = tmp_path / "market"
    monkeypatch.setattr(bhavcopy_downloader, "RAW_DIR", legacy_root)
    monkeypatch.setattr(
        bhavcopy_downloader,
        "MARKET_DATA_STORE",
        ParquetMarketDataStore(root),
    )
    monkeypatch.setattr(
        bhavcopy_downloader,
        "get_nse_universe_symbols",
        lambda: ["RELIANCE.NS"],
    )
    monkeypatch.setattr(
        bhavcopy_downloader.yf,
        "download",
        lambda **kwargs: _mock_yahoo_download(invalidate=True),
    )

    result = bhavcopy_downloader.download_bulk_history(
        date(2026, 12, 18),
        days=30,
    )

    assert result == {}
    assert not (legacy_root / "bhavcopy_2026-12-18.parquet").exists()
    assert not (root / "raw").exists()
    assert not (root / "normalized").exists()


@pytest.mark.parametrize("existing_partition", ["raw", "normalized"])
def test_daily_downloader_existing_partition_is_not_overwritten(
    tmp_path, monkeypatch, existing_partition
):
    from satellites.s1_universe import bhavcopy_downloader

    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    root = tmp_path / "market"
    store = ParquetMarketDataStore(root)
    source_data = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "date": ["2026-12-18"],
            "open": [100.0],
            "high": [110.0],
            "low": [95.0],
            "close": [105.0],
            "volume": [1000],
            "traded_value_cr": [0.01],
        }
    )
    if existing_partition == "raw":
        partition_path = store.write_source(
            source_data,
            source="yfinance",
            trading_date="2026-12-18",
        )
    else:
        partition_path = store.write_normalized(
            pd.DataFrame(
                {
                    "symbol": ["RELIANCE"],
                    "exchange": ["NSE"],
                    "trading_date": ["2026-12-18"],
                    "open": [100.0],
                    "high": [110.0],
                    "low": [95.0],
                    "close": [105.0],
                    "volume": [1000],
                    "source": ["yfinance"],
                    "ingestion_timestamp": ["2026-12-18T12:00:00Z"],
                }
            )
        )
    original = partition_path.read_bytes()

    monkeypatch.setattr(bhavcopy_downloader, "RAW_DIR", legacy_root)
    monkeypatch.setattr(bhavcopy_downloader, "MARKET_DATA_STORE", store)
    monkeypatch.setattr(
        bhavcopy_downloader,
        "get_nse_universe_symbols",
        lambda: ["RELIANCE.NS"],
    )
    monkeypatch.setattr(
        bhavcopy_downloader.yf,
        "download",
        lambda **kwargs: _mock_yahoo_download(),
    )

    bhavcopy_downloader.download_bulk_history(
        date(2026, 12, 18),
        days=30,
    )

    assert partition_path.read_bytes() == original
    assert not (legacy_root / "bhavcopy_2026-12-18.parquet").exists()


def test_historical_downloader_existing_canonical_partition_skips_legacy_file(
    tmp_path, monkeypatch
):
    from satellites.s1_universe import historical_downloader

    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    store = ParquetMarketDataStore(tmp_path / "market")
    store.write_normalized(
        pd.DataFrame(
            {
                "symbol": ["RELIANCE"],
                "exchange": ["NSE"],
                "trading_date": ["2026-12-18"],
                "open": [100.0],
                "high": [110.0],
                "low": [95.0],
                "close": [105.0],
                "volume": [1000],
                "source": ["yfinance"],
                "ingestion_timestamp": ["2026-12-18T12:00:00Z"],
            }
        )
    )
    monkeypatch.setattr(historical_downloader, "RAW_DIR", legacy_root)
    monkeypatch.setattr(historical_downloader, "MARKET_DATA_STORE", store)
    monkeypatch.setattr(
        historical_downloader,
        "_local_path",
        lambda trading_date: legacy_root
        / f"bhavcopy_{trading_date.isoformat()}.parquet",
    )
    monkeypatch.setattr(
        historical_downloader.yf,
        "download",
        lambda **kwargs: _mock_yahoo_download(),
    )

    saved = historical_downloader.download_year_chunk(
        ["RELIANCE.NS", "TCS.NS"],
        "2026-12-18",
        "2026-12-20",
    )

    assert saved == 0
    assert not (legacy_root / "bhavcopy_2026-12-18.parquet").exists()


@pytest.fixture
def valid_market_data():
    return pd.DataFrame(
        {
            "symbol": ["RELIANCE", "TCS"],
            "exchange": ["NSE", "NSE"],
            "trading_date": ["2026-12-18", "2026-12-18"],
            "open": [100.0, 200.0],
            "high": [110.0, 210.0],
            "low": [95.0, 195.0],
            "close": [105.0, 205.0],
            "volume": [1000, 2000],
            "source": ["fixture", "fixture"],
            "ingestion_timestamp": [
                "2026-12-18T12:00:00Z",
                "2026-12-18T12:00:00Z",
            ],
        }
    )


def test_valid_ohlcv_is_returned_in_canonical_schema(valid_market_data):
    result = validate_market_data(valid_market_data)

    assert tuple(result.columns) == MARKET_DATA_COLUMNS
    assert is_datetime64_any_dtype(result["trading_date"].dtype)
    assert str(result["ingestion_timestamp"].dtype) == "datetime64[ns, UTC]"
    assert str(result["volume"].dtype) == "int64"
    assert result.loc[0, "symbol"] == "RELIANCE"


def test_duplicate_exchange_symbol_and_date_records_are_rejected(valid_market_data):
    duplicated = pd.concat(
        [valid_market_data, valid_market_data.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(
        MarketDataValidationError,
        match="Duplicate exchange/symbol/trading_date",
    ):
        validate_market_data(duplicated)


def test_same_symbol_and_date_on_different_exchanges_is_accepted(valid_market_data):
    second_exchange = valid_market_data.iloc[[0]].copy()
    second_exchange["exchange"] = "BSE"
    records = pd.concat([valid_market_data.iloc[[0]], second_exchange], ignore_index=True)

    result = validate_market_data(records)

    assert result[["exchange", "symbol"]].to_dict("records") == [
        {"exchange": "NSE", "symbol": "RELIANCE"},
        {"exchange": "BSE", "symbol": "RELIANCE"},
    ]


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("high", 99.0),
        ("low", 106.0),
    ],
)
def test_invalid_ohlc_relationships_are_rejected(
    valid_market_data, column, value
):
    valid_market_data.loc[0, column] = value

    with pytest.raises(MarketDataValidationError, match="Invalid OHLC relationship"):
        validate_market_data(valid_market_data)


@pytest.mark.parametrize("column", list(MARKET_DATA_COLUMNS))
def test_missing_values_are_rejected(valid_market_data, column):
    valid_market_data.loc[0, column] = None

    with pytest.raises(MarketDataValidationError, match="Missing values"):
        validate_market_data(valid_market_data)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("open", -0.01),
        ("volume", -1),
    ],
)
def test_negative_prices_and_volume_are_rejected(
    valid_market_data, column, value
):
    valid_market_data.loc[0, column] = value

    with pytest.raises(MarketDataValidationError, match="must not be negative"):
        validate_market_data(valid_market_data)


def test_missing_and_unexpected_columns_are_rejected(valid_market_data):
    with pytest.raises(MarketDataValidationError, match="Missing required"):
        validate_market_data(valid_market_data.drop(columns="exchange"))

    with pytest.raises(MarketDataValidationError, match="Unexpected"):
        validate_market_data(valid_market_data.assign(unused_field=1))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("trading_date", "not-a-date", "Invalid trading_date"),
        ("trading_date", "2026-12-18T09:30:00", "must represent dates"),
        ("ingestion_timestamp", "not-a-timestamp", "Invalid ingestion_timestamp"),
    ],
)
def test_invalid_dates_and_timestamps_are_rejected(
    valid_market_data, column, value, message
):
    valid_market_data.loc[0, column] = value

    with pytest.raises(MarketDataValidationError, match=message):
        validate_market_data(valid_market_data)


def test_canonicalize_bhavcopy_maps_existing_s1_schema():
    legacy = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "date": ["2026-12-18"],
            "open": [100.0],
            "high": [110.0],
            "low": [95.0],
            "close": [105.0],
            "volume": [1000],
            "traded_value_cr": [0.01],
        }
    )

    normalized = canonicalize_bhavcopy(
        legacy,
        ingestion_timestamp=datetime(2026, 12, 18, tzinfo=timezone.utc),
    )

    assert tuple(normalized.columns) == MARKET_DATA_COLUMNS
    assert normalized.loc[0, "exchange"] == "NSE"
    assert normalized.loc[0, "source"] == "yfinance"


def test_parquet_store_keeps_source_and_normalized_data_separate(
    tmp_path, valid_market_data
):
    store = ParquetMarketDataStore(tmp_path / "market")
    source_data = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "date": ["2026-12-18"],
            "open": [100.0],
            "high": [110.0],
            "low": [95.0],
            "close": [105.0],
            "volume": [1000],
            "provider_extra": ["retained"],
        }
    )

    raw_path = store.write_source(
        source_data,
        source="provider_a",
        trading_date="2026-12-18",
    )
    normalized_path = store.write_normalized(valid_market_data)

    assert raw_path.exists()
    assert normalized_path.exists()
    assert raw_path.parent.parent.parent == tmp_path / "market" / "raw"
    assert normalized_path.parent.parent == tmp_path / "market" / "normalized"
    assert pd.read_parquet(raw_path).equals(source_data)
    assert tuple(pd.read_parquet(normalized_path).columns) == MARKET_DATA_COLUMNS


def test_bhavcopy_ingestion_persists_raw_before_canonical_data(
    tmp_path,
):
    source_data = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "date": ["2026-12-18"],
            "open": [100.0],
            "high": [110.0],
            "low": [95.0],
            "close": [105.0],
            "volume": [1000],
            "traded_value_cr": [0.01],
        }
    )
    store = ParquetMarketDataStore(tmp_path / "market")

    raw_path, normalized_path = store.ingest_bhavcopy(
        source_data,
        source="provider_a",
        trading_date="2026-12-18",
        ingestion_timestamp="2026-12-18T12:00:00Z",
    )

    raw = pd.read_parquet(raw_path)
    normalized = pd.read_parquet(normalized_path)
    assert "traded_value_cr" in raw.columns
    assert "traded_value_cr" not in normalized.columns
    assert tuple(normalized.columns) == MARKET_DATA_COLUMNS
    assert normalized.loc[0, "source"] == "provider_a"


def test_normalized_parquet_partition_requires_one_trading_date(
    tmp_path, valid_market_data
):
    valid_market_data.loc[1, "trading_date"] = "2026-12-19"

    with pytest.raises(MarketDataValidationError, match="exactly one trading date"):
        ParquetMarketDataStore(tmp_path).write_normalized(valid_market_data)


def test_existing_raw_partition_is_unchanged_after_second_write(tmp_path):
    store = ParquetMarketDataStore(tmp_path / "market")
    original = pd.DataFrame({"value": ["original"]})
    raw_path = store.write_source(
        original,
        source="provider_a",
        trading_date="2026-12-18",
    )
    original_bytes = raw_path.read_bytes()

    with pytest.raises(FileExistsError, match="partition already exists"):
        store.write_source(
            pd.DataFrame({"value": ["replacement"]}),
            source="provider_a",
            trading_date="2026-12-18",
        )

    assert raw_path.read_bytes() == original_bytes
    assert pd.read_parquet(raw_path).equals(original)


def test_existing_normalized_partition_is_unchanged_after_second_write(
    tmp_path, valid_market_data
):
    store = ParquetMarketDataStore(tmp_path / "market")
    normalized_path = store.write_normalized(valid_market_data)
    original_bytes = normalized_path.read_bytes()
    replacement = valid_market_data.copy()
    replacement.loc[0, "close"] = 106.0

    with pytest.raises(FileExistsError, match="partition already exists"):
        store.write_normalized(replacement)

    assert normalized_path.read_bytes() == original_bytes
    assert pd.read_parquet(normalized_path).loc[0, "close"] == 105.0


@pytest.mark.parametrize("partition", ["raw", "normalized"])
def test_failed_parquet_write_cleans_temporary_file(
    tmp_path, valid_market_data, monkeypatch, partition
):
    store = ParquetMarketDataStore(tmp_path / "market")

    def fail_write(*args, **kwargs):
        raise OSError("simulated parquet write failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_write)
    with pytest.raises(OSError, match="simulated parquet write failure"):
        if partition == "raw":
            store.write_source(
                pd.DataFrame({"value": [1]}),
                source="provider_a",
                trading_date="2026-12-18",
            )
        else:
            store.write_normalized(valid_market_data)

    assert list((tmp_path / "market").rglob("*.tmp")) == []


def test_bhavcopy_partition_date_mismatch_writes_no_partitions(tmp_path):
    source_data = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "date": ["2026-12-19"],
            "open": [100.0],
            "high": [110.0],
            "low": [95.0],
            "close": [105.0],
            "volume": [1000],
        }
    )
    root = tmp_path / "market"
    store = ParquetMarketDataStore(root)

    with pytest.raises(MarketDataValidationError, match="requested trading date"):
        store.ingest_bhavcopy(
            source_data,
            source="provider_a",
            trading_date="2026-12-18",
        )

    assert not (root / "raw").exists()
    assert not (root / "normalized").exists()


def test_empty_bhavcopy_input_creates_no_partitions(tmp_path):
    source_data = pd.DataFrame(
        columns=[
            "symbol",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
    )
    root = tmp_path / "market"
    store = ParquetMarketDataStore(root)

    with pytest.raises(MarketDataValidationError, match="at least one record"):
        store.ingest_bhavcopy(
            source_data,
            source="provider_a",
            trading_date="2026-12-18",
        )

    assert not (root / "raw").exists()
    assert not (root / "normalized").exists()


def test_existing_normalized_partition_prevents_raw_ingestion(
    tmp_path, valid_market_data
):
    root = tmp_path / "market"
    store = ParquetMarketDataStore(root)
    normalized_path = store.write_normalized(valid_market_data)
    original_normalized = normalized_path.read_bytes()
    source_data = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "date": ["2026-12-18"],
            "open": [100.0],
            "high": [110.0],
            "low": [95.0],
            "close": [105.0],
            "volume": [1000],
        }
    )

    with pytest.raises(FileExistsError, match="partition already exists"):
        store.ingest_bhavcopy(
            source_data,
            source="provider_a",
            trading_date="2026-12-18",
        )

    assert normalized_path.read_bytes() == original_normalized
    assert not (root / "raw").exists()


def test_existing_raw_partition_prevents_normalized_ingestion(tmp_path):
    root = tmp_path / "market"
    store = ParquetMarketDataStore(root)
    source_data = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "date": ["2026-12-18"],
            "open": [100.0],
            "high": [110.0],
            "low": [95.0],
            "close": [105.0],
            "volume": [1000],
        }
    )
    raw_path = store.write_source(
        source_data,
        source="provider_a",
        trading_date="2026-12-18",
    )
    original_raw = raw_path.read_bytes()

    with pytest.raises(FileExistsError, match="partition already exists"):
        store.ingest_bhavcopy(
            source_data,
            source="provider_a",
            trading_date="2026-12-18",
        )

    assert raw_path.read_bytes() == original_raw
    assert not (root / "normalized").exists()


def test_invalid_requested_trading_date_writes_no_partitions(tmp_path):
    source_data = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "date": ["2026-12-18"],
            "open": [100.0],
            "high": [110.0],
            "low": [95.0],
            "close": [105.0],
            "volume": [1000],
        }
    )
    root = tmp_path / "market"
    store = ParquetMarketDataStore(root)

    with pytest.raises(ValueError, match="Invalid trading date"):
        store.ingest_bhavcopy(
            source_data,
            source="provider_a",
            trading_date="not-a-date",
        )

    assert not (root / "raw").exists()
    assert not (root / "normalized").exists()


def test_store_reads_canonical_normalized_range(tmp_path):
    store = ParquetMarketDataStore(tmp_path / "market")
    canonical = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "exchange": ["NSE"],
            "trading_date": ["2026-12-18"],
            "open": [100.0],
            "high": [110.0],
            "low": [95.0],
            "close": [105.0],
            "volume": [1000],
            "source": ["yfinance"],
            "ingestion_timestamp": ["2026-12-18T12:00:00Z"],
        }
    )
    store.write_normalized(canonical)

    result = store.read_normalized_range(
        "2026-12-17",
        "2026-12-18",
        symbols=["RELIANCE"],
    )

    assert tuple(result.columns) == MARKET_DATA_COLUMNS
    assert len(result) == 1
    assert result.loc[0, "symbol"] == "RELIANCE"


def test_s3_loads_canonical_market_data_and_preserves_explicit_sentiment(
    tmp_path, monkeypatch
):
    from satellites.s3_features import feature_engineer

    store = ParquetMarketDataStore(tmp_path / "market")
    end_date = date(2026, 12, 18)
    for offset in range(30):
        trading_date = end_date - timedelta(days=29 - offset)
        close = 100.0 + offset
        store.write_normalized(
            pd.DataFrame(
                {
                    "symbol": ["RELIANCE"],
                    "exchange": ["NSE"],
                    "trading_date": [trading_date.isoformat()],
                    "open": [close - 1.0],
                    "high": [close + 2.0],
                    "low": [close - 2.0],
                    "close": [close],
                    "volume": [100000 + offset],
                    "source": ["yfinance"],
                    "ingestion_timestamp": [
                        "2026-12-18T12:00:00Z"
                    ],
                }
            )
        )

    monkeypatch.setattr(feature_engineer, "MARKET_DATA_STORE", store)
    monkeypatch.setattr(feature_engineer, "PROCESSED_DIR", tmp_path / "processed")
    universe = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "close": [129.0],
        }
    )
    sentiment = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "raw_sentiment": [0.25],
            "sentiment_momentum": [0.05],
            "sentiment_volume": [1.2],
            "sentiment_volatility": [0.10],
        }
    )

    result = feature_engineer.build_feature_matrix(
        universe,
        end_date,
        sentiment_df=sentiment,
    )

    assert result is not None
    assert result["n_stocks"] == 1
    assert tuple(result["xgb"]["symbol"]) == ("RELIANCE",)
    assert result["xgb"].loc[0, "raw_sentiment"] == pytest.approx(0.25)
    assert result["xgb"].loc[0, "close"] == pytest.approx(129.0)
    assert {"ret_1d", "vol_ratio_5d", "rsi_14"}.issubset(
        set(result["xgb"].columns)
    )


def test_s3_missing_canonical_market_data_raises_actionable_error(tmp_path, monkeypatch):
    from satellites.s3_features import feature_engineer

    monkeypatch.setattr(
        feature_engineer,
        "MARKET_DATA_STORE",
        ParquetMarketDataStore(tmp_path / "missing_market"),
    )

    with pytest.raises(FileNotFoundError, match="Canonical normalized market data is missing"):
        feature_engineer.load_price_history(
            ["RELIANCE"],
            date(2026, 12, 18),
            lookback_days=120,
        )


def test_download_reaches_back_over_a_long_break(tmp_path, monkeypatch):
    from satellites.s1_universe import universe_builder

    (tmp_path / "bhavcopy").mkdir()
    (tmp_path / "bhavcopy" / "bhavcopy_2026-08-31.parquet").touch()
    monkeypatch.setattr(universe_builder, "RAW_DIR", tmp_path)
    monkeypatch.setattr(universe_builder, "get_last_trading_day", lambda _: None)
    calls = []
    monkeypatch.setattr(
        universe_builder, "download_bulk_history", lambda **kwargs: calls.append(kwargs)
    )

    universe_builder.build_universe(date(2026, 12, 24))

    assert calls == [{"end_date": date(2026, 12, 24), "days": 115}]
