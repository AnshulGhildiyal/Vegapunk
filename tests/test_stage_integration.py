import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest

from vegapunk.contracts import PipelineContext, RunMetadata
from vegapunk import stages


def _context(tmp_path, run_date="2026-12-21"):
    config = {
        "paths": {"models_incumbent": str(tmp_path / "models" / "incumbent")},
        "s4": {"top_n_signals": 20},
    }
    return PipelineContext(
        config=config,
        metadata=RunMetadata(
            run_id="stage-integration-test",
            run_date=run_date,
            started_at="2026-12-21T00:00:00+00:00",
            dry_run=False,
        ),
        dry_run=False,
    )


def test_real_s1_passes_approved_universe_to_adapter(monkeypatch, tmp_path):
    universe = pd.DataFrame(
        {"symbol": ["RELIANCE", "TCS"], "close": [100.0, 200.0]}
    )
    captured = {}

    def build_universe(run_date):
        captured["run_date"] = run_date
        return universe

    from satellites.s1_universe import universe_builder

    monkeypatch.setattr(universe_builder, "build_universe", build_universe)
    result = stages._run_s1(_context(tmp_path), {})

    assert result["universe"].equals(universe)
    assert captured["run_date"].isoformat() == "2026-12-21"


def test_real_s2_passes_s1_universe_symbols(monkeypatch, tmp_path):
    universe = pd.DataFrame(
        {"symbol": ["RELIANCE", "TCS"], "close": [100.0, 200.0]}
    )
    sentiment = pd.DataFrame(
        {"symbol": ["RELIANCE", "TCS"], "raw_sentiment": [0.2, -0.1]}
    )
    captured = {}

    def build_sentiment(run_date, symbols):
        captured["run_date"] = run_date
        captured["symbols"] = symbols
        return sentiment

    from satellites.s2_sentiment import sentiment_engine

    monkeypatch.setattr(
        sentiment_engine,
        "build_sentiment_features",
        build_sentiment,
    )
    result = stages._run_s2(
        _context(tmp_path),
        {"S1": {"universe": universe}},
    )

    assert result["sentiment"].equals(sentiment)
    assert captured["symbols"] == ["RELIANCE", "TCS"]
    assert captured["run_date"].isoformat() == "2026-12-21"


def test_real_s3_passes_universe_and_s2_sentiment(monkeypatch, tmp_path):
    universe = pd.DataFrame(
        {"symbol": ["RELIANCE"], "close": [100.0]}
    )
    sentiment = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "raw_sentiment": [0.25],
            "sentiment_momentum": [0.05],
            "sentiment_volume": [1.2],
            "sentiment_volatility": [0.1],
        }
    )
    features = pd.DataFrame(
        {"symbol": ["RELIANCE"], "ret_1d": [0.01]}
    )
    captured = {}

    def build_feature_matrix(universe_arg, run_date, sentiment_df=None):
        captured["universe"] = universe_arg
        captured["run_date"] = run_date
        captured["sentiment"] = sentiment_df
        return {"xgb": features}

    from satellites.s3_features import feature_engineer

    monkeypatch.setattr(
        feature_engineer,
        "build_feature_matrix",
        build_feature_matrix,
    )
    result = stages._run_s3(
        _context(tmp_path),
        {
            "S1": {"universe": universe},
            "S2": {"sentiment": sentiment},
        },
    )

    assert result["features"].equals(features)
    assert captured["universe"].equals(universe)
    assert captured["sentiment"].equals(sentiment)
    assert captured["run_date"].isoformat() == "2026-12-21"


def test_real_s7_passes_regime_output_to_s4(monkeypatch, tmp_path):
    context = _context(tmp_path)
    model_path = tmp_path / "models" / "incumbent" / "hmm_model.pkl"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"mock-model")
    regime = {
        "date": "2026-12-21",
        "regime_label": "RANGING",
        "confidence": 0.95,
    }

    from satellites.s7_regime import regime_detector

    monkeypatch.setattr(
        regime_detector,
        "detect_regime",
        lambda run_date: regime,
    )
    regime_result = stages._run_s7(context, {})

    features = pd.DataFrame(
        {"symbol": ["RELIANCE"], "ret_1d": [0.01]}
    )
    captured = {}

    def predict_today(features_arg, regime_label):
        captured["features"] = features_arg
        captured["regime"] = regime_label
        return pd.DataFrame(
            {
                "symbol": ["RELIANCE"],
                "direction": ["LONG"],
                "xgb_pred": [0.7],
                "confidence": [0.4],
            }
        )

    from satellites.s4_forecaster import xgb_model

    monkeypatch.setattr(xgb_model, "predict_today", predict_today)
    forecast_result = stages._run_s4(
        context,
        {
            "S3": {"features": features},
            "S7": regime_result,
        },
    )

    assert captured["features"].equals(features)
    assert captured["regime"] == "RANGING"
    assert forecast_result["regime"] == "RANGING"
    assert forecast_result["signals"].loc[0, "symbol"] == "RELIANCE"


def test_real_s6_passes_s1_prices_s4_signals_and_regime(monkeypatch, tmp_path):
    universe = pd.DataFrame(
        {
            "symbol": ["RELIANCE", "TCS"],
            "close": [100.0, 200.0],
        }
    )
    signals = pd.DataFrame(
        {
            "symbol": ["RELIANCE"],
            "direction": ["LONG"],
            "xgb_pred": [0.7],
        }
    )
    captured = {}

    class MockPaperTrader:
        def run_day(
            self,
            *,
            signals,
            current_prices,
            regime,
            run_date,
        ):
            captured["signals"] = signals
            captured["current_prices"] = current_prices
            captured["regime"] = regime
            captured["run_date"] = run_date
            return {
                "entries": 1,
                "exits": 0,
                "portfolio_value": 500000.0,
                "total_return": 0.0,
                "circuit_breaker": "CLEAR",
            }

    from satellites.s6_executor import paper_trader

    monkeypatch.setattr(paper_trader, "PaperTrader", MockPaperTrader)
    result = stages._run_s6(
        _context(tmp_path),
        {
            "S1": {"universe": universe},
            "S4": {"signals": signals, "regime": "RANGING"},
        },
    )

    assert captured["signals"].equals(signals)
    assert captured["current_prices"] == {
        "RELIANCE": 100.0,
        "TCS": 200.0,
    }
    assert captured["regime"] == "RANGING"
    assert captured["run_date"] == "2026-12-21"
    assert result["execution"]["entries"] == 1


def test_real_s5_returns_monitoring_and_retraining_status(monkeypatch, tmp_path):
    monitoring = {
        "retrain_triggered": True,
        "accuracy": {"status": "ok", "accuracy": 0.6},
        "drift": {"status": "ok"},
        "portfolio_health": {"status": "ok"},
    }

    from satellites.s5_retraining import monitor

    monkeypatch.setattr(monitor, "run_monitoring", lambda: monitoring)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stderr=""),
    )
    result = stages._run_s5(_context(tmp_path), {})

    assert result["monitoring"] is monitoring
    assert result["retraining"] == {
        "requested": True,
        "attempted": True,
        "succeeded": True,
        "error": None,
    }


def test_real_s2_rejects_empty_upstream_universe(tmp_path):
    with pytest.raises(RuntimeError, match="non-empty S1 approved universe"):
        stages._run_s2(
            _context(tmp_path),
            {"S1": {"universe": pd.DataFrame()}},
        )


@pytest.mark.parametrize(
    ("stage", "inputs", "message"),
    [
        (
            "_run_s3",
            {"S1": {"universe": pd.DataFrame()}, "S2": {"sentiment": pd.DataFrame()}},
            "non-empty S1",
        ),
        (
            "_run_s4",
            {"S3": {"features": pd.DataFrame()}, "S7": {"regime": {"regime_label": "RANGING"}}},
            "non-empty S3",
        ),
        (
            "_run_s6",
            {
                "S1": {"universe": pd.DataFrame()},
                "S4": {"signals": pd.DataFrame(), "regime": "RANGING"},
            },
            "non-empty S1",
        ),
    ],
)
def test_real_adapters_reject_empty_upstream_outputs(
    tmp_path, stage, inputs, message
):
    adapter = getattr(stages, stage)
    with pytest.raises(RuntimeError, match=message):
        adapter(_context(tmp_path), inputs)


def test_real_s5_rejects_invalid_monitoring_output(monkeypatch, tmp_path):
    from satellites.s5_retraining import monitor

    monkeypatch.setattr(monitor, "run_monitoring", lambda: None)

    with pytest.raises(RuntimeError, match="invalid monitoring result"):
        stages._run_s5(_context(tmp_path), {})


def test_weekend_forecasts_are_logged_under_the_last_session(monkeypatch, tmp_path):
    from contextlib import closing
    import sqlite3

    from satellites.s4_forecaster import xgb_model

    context = _context(tmp_path, run_date="2026-12-27")  # a Sunday
    context.config["paths"]["data_trades"] = str(tmp_path / "trades")
    monkeypatch.setattr(
        xgb_model,
        "predict_today",
        lambda *_: pd.DataFrame(
            {"symbol": ["TCS"], "direction": ["LONG"], "xgb_pred": [0.7]}
        ),
    )

    stages._run_s4(
        context,
        {
            "S3": {"features": pd.DataFrame({"symbol": ["TCS"], "date": ["2026-12-24"]})},
            "S7": {"regime": {"regime_label": "RANGING"}},
        },
    )

    with closing(sqlite3.connect(tmp_path / "records" / "predictions.sqlite3")) as db:
        assert db.execute("SELECT run_date FROM predictions").fetchall() == [("2026-12-24",)]


def test_retraining_can_be_switched_off_for_a_frozen_test(monkeypatch, tmp_path):
    from satellites.s5_retraining import monitor

    context = _context(tmp_path)
    context.config["s5"] = {"auto_retrain": False}
    monkeypatch.setattr(monitor, "run_monitoring", lambda: {"retrain_triggered": True})
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: pytest.fail("retraining started"))

    result = stages._run_s5(context, {})

    assert result["retraining"]["requested"] is True
    assert result["retraining"]["attempted"] is False
