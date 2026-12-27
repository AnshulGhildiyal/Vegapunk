from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from loguru import logger

from vegapunk.contracts import PipelineContext
from vegapunk.prediction_log import log_predictions
from vegapunk.registry import SatelliteRegistry, StageDefinition


def _run_date(context: PipelineContext) -> date:
    return date.fromisoformat(context.metadata.run_date)


def _dry_universe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["RELIANCE", "TCS", "INFY", "SBIN", "ITC"],
            "close": [100.0, 110.0, 120.0, 130.0, 140.0],
        }
    )


def _run_s1(
    context: PipelineContext,
    inputs: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    if context.dry_run:
        return {"universe": _dry_universe()}

    from satellites.s1_universe.universe_builder import build_universe

    universe = build_universe(_run_date(context))
    if universe is None or universe.empty:
        raise RuntimeError("S1 produced no approved universe")
    return {"universe": universe}


def _run_s2(
    context: PipelineContext,
    inputs: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    universe = inputs.get("S1", {}).get("universe")
    if not isinstance(universe, pd.DataFrame) or universe.empty:
        raise RuntimeError("S2 requires a non-empty S1 approved universe")
    if "symbol" not in universe.columns:
        raise RuntimeError("S2 requires an S1 universe with a symbol column")
    if universe["symbol"].isna().any():
        raise RuntimeError("S2 requires valid S1 universe symbols")
    symbols = universe["symbol"].tolist()
    if context.dry_run:
        return {
            "sentiment": pd.DataFrame(
                {
                    "symbol": symbols,
                    "raw_sentiment": [0.1] * len(symbols),
                    "sentiment_momentum": [0.0] * len(symbols),
                    "sentiment_volume": [0.0] * len(symbols),
                    "sentiment_volatility": [0.0] * len(symbols),
                }
            )
        }

    from satellites.s2_sentiment.sentiment_engine import build_sentiment_features

    sentiment = build_sentiment_features(_run_date(context), symbols)
    if sentiment is None or sentiment.empty:
        raise RuntimeError("S2 produced no sentiment features")
    return {"sentiment": sentiment}


def _run_s3(
    context: PipelineContext,
    inputs: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    universe = inputs.get("S1", {}).get("universe")
    sentiment = inputs.get("S2", {}).get("sentiment")
    if not isinstance(universe, pd.DataFrame) or universe.empty:
        raise RuntimeError("S3 requires a non-empty S1 approved universe")
    if not isinstance(sentiment, pd.DataFrame) or sentiment.empty:
        raise RuntimeError("S3 requires non-empty S2 sentiment features")
    if "symbol" not in sentiment.columns:
        raise RuntimeError("S3 requires S2 sentiment with a symbol column")
    if context.dry_run:
        features = universe.merge(sentiment, on="symbol", how="left")
        features["ret_5d"] = 0.01
        return {"features": features}

    from satellites.s3_features.feature_engineer import build_feature_matrix

    result = build_feature_matrix(
        universe,
        _run_date(context),
        sentiment_df=sentiment,
    )
    if result is None or result.get("xgb") is None or result["xgb"].empty:
        raise RuntimeError("S3 could not build a feature matrix")
    return {"features": result["xgb"]}


def _run_s7(
    context: PipelineContext,
    inputs: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    if context.dry_run:
        return {
            "regime": {
                "date": context.metadata.run_date,
                "regime_label": "RANGING",
                "confidence": 1.0,
                "days_in_regime": 1,
            }
        }

    model_path = Path(context.config["paths"]["models_incumbent"]) / "hmm_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Incumbent HMM model not found at {model_path}. "
            "Train and approve an HMM model before running S7 inference."
        )

    from satellites.s7_regime.regime_detector import detect_regime

    regime = detect_regime(_run_date(context))
    if not isinstance(regime, dict):
        raise RuntimeError("S7 returned an invalid regime result")
    if regime.get("regime_label") in (None, "", "UNKNOWN"):
        raise RuntimeError("S7 returned UNKNOWN; regime inference is unavailable")
    return {"regime": regime}


def _run_s4(
    context: PipelineContext,
    inputs: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    features = inputs.get("S3", {}).get("features")
    regime = inputs.get("S7", {}).get("regime")
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise RuntimeError("S4 requires a non-empty S3 feature matrix")
    if "symbol" not in features.columns:
        raise RuntimeError("S4 requires S3 features with a symbol column")
    if not isinstance(regime, dict):
        raise RuntimeError("S4 requires a valid S7 regime output")
    if not regime.get("regime_label"):
        raise RuntimeError("S4 requires an S7 regime label")
    if context.dry_run:
        signals = pd.DataFrame(
            {
                "symbol": features["symbol"].head(2).tolist(),
                "direction": ["LONG", "SHORT"],
                "xgb_pred": [0.7, 0.3],
                "confidence": [0.4, 0.4],
            }
        )
        return {"signals": signals, "regime": regime["regime_label"]}

    from satellites.s4_forecaster.xgb_model import predict_today

    predictions = predict_today(features.copy(), regime["regime_label"])
    if predictions is None or predictions.empty:
        raise RuntimeError("S4 produced no forecast signals")

    trades_dir = context.config["paths"].get("data_trades")
    if trades_dir:
        # On weekends/holidays the prices are from the last session, so log that date.
        session = (
            str(features["date"].max())[:10]
            if "date" in features.columns
            else context.metadata.run_date
        )
        log_predictions(
            Path(trades_dir).parent / "records" / "predictions.sqlite3",
            session,
            predictions,
            regime["regime_label"],
            Path(context.config["paths"]["models_incumbent"])
            / f"xgb_{regime['regime_label'].lower()}.pkl",
        )

    limit = context.config["s4"].get("top_n_signals", 20)
    longs = predictions[predictions["direction"] == "LONG"].head(limit)
    shorts = predictions[predictions["direction"] == "SHORT"].tail(limit)
    return {
        "signals": pd.concat([longs, shorts]),
        "regime": regime["regime_label"],
    }


def _run_s5(
    context: PipelineContext,
    inputs: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    if context.dry_run:
        return {
            "monitoring": {
                "retrain_triggered": False,
                "accuracy": {"status": "dry_run"},
                "drift": {"status": "dry_run"},
                "portfolio_health": {"status": "dry_run"},
            },
            "retraining": {
                "requested": False,
                "attempted": False,
                "succeeded": None,
                "error": None,
            },
        }

    from satellites.s5_retraining.monitor import run_monitoring

    monitoring = run_monitoring()
    if not isinstance(monitoring, dict):
        raise RuntimeError("S5 returned an invalid monitoring result")
    if "retrain_triggered" not in monitoring:
        raise RuntimeError("S5 monitoring result is missing retrain_triggered")
    retraining_requested = bool(monitoring.get("retrain_triggered"))
    retraining = {
        "requested": retraining_requested,
        "attempted": False,
        "succeeded": None,
        "error": None,
    }
    if retraining_requested and not context.config.get("s5", {}).get("auto_retrain", True):
        logger.warning("[S5] Retraining recommended but auto_retrain is off")
    elif retraining_requested:
        import subprocess
        import sys

        retraining["attempted"] = True
        try:
            retrain = subprocess.run(
                [sys.executable, "satellites/s4_forecaster/xgb_model.py"],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            retraining["succeeded"] = retrain.returncode == 0
            if not retraining["succeeded"]:
                retraining["error"] = (
                    retrain.stderr[-200:]
                    or f"Retraining process exited with status {retrain.returncode}"
                )
                logger.warning(
                    f"[S5] Retraining failed: {retraining['error']}"
                )
        except subprocess.TimeoutExpired as exc:
            retraining["succeeded"] = False
            retraining["error"] = (
                f"Retraining timed out after {exc.timeout} seconds"
            )
            logger.warning(f"[S5] {retraining['error']}")
        except OSError as exc:
            retraining["succeeded"] = False
            retraining["error"] = f"Retraining could not start: {exc}"
            logger.warning(f"[S5] Retraining could not complete: {exc}")
    return {"monitoring": monitoring, "retraining": retraining}


def _run_s6(
    context: PipelineContext,
    inputs: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    if context.dry_run:
        return {
            "execution": {
                "mode": "paper",
                "portfolio_state_modified": False,
                "trades_entered": 0,
                "trades_exited": 0,
            }
        }

    from satellites.s6_executor.paper_trader import PaperTrader

    universe = inputs.get("S1", {}).get("universe")
    signals = inputs.get("S4", {}).get("signals")
    regime = inputs.get("S4", {}).get("regime")
    if not isinstance(universe, pd.DataFrame) or universe.empty:
        raise RuntimeError("S6 requires a non-empty S1 approved universe")
    if not {"symbol", "close"}.issubset(set(universe.columns)):
        raise RuntimeError("S6 requires S1 universe symbol and close columns")
    if not isinstance(signals, pd.DataFrame) or signals.empty:
        raise RuntimeError("S6 requires non-empty S4 forecast signals")
    if not {"symbol", "direction"}.issubset(set(signals.columns)):
        raise RuntimeError("S6 requires S4 symbol and direction columns")
    if not isinstance(regime, str) or not regime.strip():
        raise RuntimeError("S6 requires a valid S4 regime label")
    current_prices = dict(zip(universe["symbol"], universe["close"]))
    if not current_prices:
        raise RuntimeError("S6 requires prices from the approved S1 universe")

    result = PaperTrader().run_day(
        signals=signals,
        current_prices=current_prices,
        regime=regime,
        run_date=context.metadata.run_date,
    )
    return {"execution": result}


def build_satellite_registry() -> SatelliteRegistry:
    registry = SatelliteRegistry()
    registry.register(
        StageDefinition("S1", "Build the approved trading universe", (), _run_s1)
    )
    registry.register(
        StageDefinition("S2", "Build per-symbol sentiment features", ("S1",), _run_s2)
    )
    registry.register(
        StageDefinition(
            "S3",
            "Build price, technical, cross-sectional, and sentiment features",
            ("S1", "S2"),
            _run_s3,
        )
    )
    registry.register(
        StageDefinition("S7", "Detect the current market regime", (), _run_s7)
    )
    registry.register(
        StageDefinition(
            "S4", "Generate regime-conditional forecasts", ("S3", "S7"), _run_s4
        )
    )
    registry.register(
        StageDefinition("S5", "Monitor model, feature, and portfolio health", (), _run_s5)
    )
    registry.register(
        StageDefinition(
            "S6", "Execute paper trades with the existing risk controls", ("S1", "S4"), _run_s6
        )
    )
    registry.validate()
    return registry
