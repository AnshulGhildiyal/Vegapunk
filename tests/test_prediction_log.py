from datetime import date

import pandas as pd

from vegapunk.prediction_log import accuracy, log_predictions, score_outcomes


def test_predictions_are_immutable_and_scored_after_five_sessions(tmp_path):
    db = tmp_path / "p.sqlite3"
    prices = tmp_path / "bhavcopy"
    prices.mkdir()
    for i in range(6):
        pd.DataFrame({"symbol": ["UP", "DOWN"], "close": [100.0 + i, 100.0 - i]}
                     ).to_parquet(prices / f"bhavcopy_2026-01-0{i + 1}.parquet")
    calls = pd.DataFrame({"symbol": ["UP", "DOWN"], "xgb_pred": [0.7, 0.6],
                          "direction": ["LONG", "LONG"]})

    assert log_predictions(db, "2026-01-01", calls, "TRENDING") == 2
    assert log_predictions(db, "2026-01-01", calls.assign(direction="SHORT"), "TRENDING") == 0
    assert score_outcomes(db, prices) == 2
    assert accuracy(db, date(2026, 1, 1)) == {"n_samples": 2, "accuracy": 0.5, "share_up": 0.5}
