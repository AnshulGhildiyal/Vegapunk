"""Create the canonical market-data store S3 reads, from the cached bhavcopy files."""
import sys
sys.path.insert(0, ".")

from pathlib import Path

import pandas as pd
from loguru import logger

from vegapunk.market_data import ParquetMarketDataStore


def main(source_dir="data/raw/bhavcopy", root="data/market_data") -> int:
    store = ParquetMarketDataStore(root)
    written = failed = 0
    for path in sorted(Path(source_dir).glob("bhavcopy_*.parquet")):
        day = path.stem.removeprefix("bhavcopy_")
        frame = pd.read_parquet(path).drop_duplicates("symbol")
        try:
            store.ingest_bhavcopy(frame, trading_date=day)
            written += 1
        except FileExistsError:
            continue
        except ValueError as exc:
            failed += 1
            logger.warning(f"{day}: {exc}")
    logger.info(f"Written {written}, rejected {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
