from datetime import date

import pandas as pd
import pytest

from satellites.s4_forecaster import xgb_model


def _feature_artifact(trading_date: str = "2026-12-18") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["RELIANCE", "TCS"],
            "date": [trading_date, trading_date],
            "close": [105.0, 205.0],
            "ret_1d": [0.01, -0.02],
            "vol_ratio_5d": [1.1, 0.9],
            "rsi_14": [55.0, 45.0],
        }
    )


def test_load_feature_artifact_reads_s3_output(tmp_path):
    trading_date = date(2026, 12, 18)
    artifact = tmp_path / f"features_{trading_date.isoformat()}.parquet"
    _feature_artifact().to_parquet(artifact, index=False)

    loaded = xgb_model.load_feature_artifact(trading_date, proc_dir=tmp_path)

    assert loaded.equals(_feature_artifact())
    assert {"symbol", "date", "close", "ret_1d"}.issubset(
        set(loaded.columns)
    )


def test_load_feature_artifact_missing_is_actionable(tmp_path):
    with pytest.raises(
        xgb_model.FeatureArtifactError,
        match="S3 feature artifact missing for 2026-12-18",
    ):
        xgb_model.load_feature_artifact(
            date(2026, 12, 18),
            proc_dir=tmp_path,
        )


def test_load_feature_artifact_rejects_record_date_mismatching_filename(tmp_path):
    trading_date = date(2026, 12, 18)
    artifact = tmp_path / f"features_{trading_date.isoformat()}.parquet"
    mismatched = _feature_artifact("2026-12-17")
    mismatched.to_parquet(artifact, index=False)

    with pytest.raises(
        xgb_model.FeatureArtifactError,
        match="expected trading date 2026-12-18 encoded in filename",
    ):
        xgb_model.load_feature_artifact(trading_date, proc_dir=tmp_path)


@pytest.mark.parametrize(
    "missing_column",
    ["symbol", "date", "close"],
)
def test_load_feature_artifact_rejects_missing_required_columns(
    tmp_path, missing_column
):
    trading_date = date(2026, 12, 18)
    artifact = tmp_path / f"features_{trading_date.isoformat()}.parquet"
    invalid = _feature_artifact().drop(columns=missing_column)
    invalid.to_parquet(artifact, index=False)

    with pytest.raises(
        xgb_model.FeatureArtifactError,
        match="missing required columns",
    ):
        xgb_model.load_feature_artifact(trading_date, proc_dir=tmp_path)


def test_load_feature_artifact_rejects_empty_input(tmp_path):
    trading_date = date(2026, 12, 18)
    artifact = tmp_path / f"features_{trading_date.isoformat()}.parquet"
    pd.DataFrame(
        columns=["symbol", "date", "close", "ret_1d"]
    ).to_parquet(artifact, index=False)

    with pytest.raises(
        xgb_model.FeatureArtifactError,
        match="contains no feature records",
    ):
        xgb_model.load_feature_artifact(trading_date, proc_dir=tmp_path)


def test_load_all_features_uses_s3_artifacts(tmp_path, monkeypatch):
    _feature_artifact("2026-12-18").to_parquet(
        tmp_path / "features_2026-12-18.parquet",
        index=False,
    )
    monkeypatch.setattr(xgb_model, "PROC_DIR", tmp_path)

    loaded = xgb_model.load_all_features(
        start_date=date(2026, 12, 18),
        end_date=date(2026, 12, 18),
    )

    assert len(loaded) == 2
    assert set(loaded["symbol"]) == {"RELIANCE", "TCS"}


def test_load_all_features_raises_when_no_s3_artifacts_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(xgb_model, "PROC_DIR", tmp_path)

    with pytest.raises(
        xgb_model.FeatureArtifactError,
        match="No S3 feature artifacts found",
    ):
        xgb_model.load_all_features(
            start_date=date(2026, 12, 18),
            end_date=date(2026, 12, 20),
        )


@pytest.mark.parametrize(
    "features_df",
    [
        pd.DataFrame(),
        pd.DataFrame({"ret_1d": [0.01]}),
        pd.DataFrame({"symbol": [None], "ret_1d": [0.01]}),
    ],
)
def test_predict_today_rejects_invalid_feature_input(features_df):
    with pytest.raises(xgb_model.FeatureArtifactError):
        xgb_model.predict_today(features_df, "RANGING")


def test_load_all_features_skips_holiday_reruns(tmp_path, monkeypatch):
    """A holiday run re-saves the last session's rows; training must not crash on it."""
    session = _feature_artifact("2026-12-24")
    session.to_parquet(tmp_path / "features_2026-12-24.parquet", index=False)
    session.to_parquet(tmp_path / "features_2026-12-25.parquet", index=False)
    monkeypatch.setattr(xgb_model, "PROC_DIR", tmp_path)

    loaded = xgb_model.load_all_features(date(2026, 12, 24), date(2026, 12, 25))

    assert len(loaded) == 2
    assert set(loaded["date"]) == {"2026-12-24"}
