"""Reproduce the performance numbers quoted in README.md.

Run from the repository root:  python evaluation/check_deployed_model.py

It only reads files that are in this repository and writes nothing. It lives outside
the folders frozen by paper-test-v1, so it does not affect the running paper test.
"""
import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import roc_auc_score

from satellites.s1_universe.bhavcopy_downloader import get_nse_universe_symbols
from satellites.s3_features.feature_engineer import (
    compute_cross_sectional_features,
    compute_price_features,
    compute_technical_features,
    compute_volume_features,
)

PORTFOLIO = Path("data/trades/archive/portfolio_state_after-run_2026-12-24.json")
MODELS = Path("models/incumbent")
MODEL_COMMITTED = pd.Timestamp("2026-06-10")  # last commit that changed models/incumbent
HORIZON = 5  # sessions, the same as the training target
SPLIT_JUMP = 0.30  # one-day falls this large are treated as unadjusted splits (VP-005)


def load_prices() -> pd.DataFrame:
    symbols = {s.removesuffix(".NS") for s in get_nse_universe_symbols()}
    files = sorted(Path("data/raw/bhavcopy").glob("bhavcopy_*.parquet"))
    prices = pd.concat(pd.read_parquet(f) for f in files)
    prices = prices[prices["symbol"].isin(symbols)].drop_duplicates(["symbol", "date"])
    prices["date"] = pd.to_datetime(prices["date"])
    return prices.sort_values(["symbol", "date"])


def newey_west_t(values: pd.Series, lags: int = HORIZON) -> float:
    """t-statistic of the mean, allowing for overlapping 5-session outcomes."""
    x = values.dropna().to_numpy()
    error = x - x.mean()
    variance = error @ error / len(x)
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (error[lag:] @ error[:-lag]) / len(x)
    return x.mean() / np.sqrt(variance / len(x))


def check_paper_portfolio(closes: pd.DataFrame) -> None:
    state = json.loads(PORTFOLIO.read_text())
    log = pd.DataFrame(state["daily_log"])
    start, end = log["date"].min(), log["date"].max()
    sessions = closes.loc[start:end].index
    run_days = set(pd.to_datetime(log["date"])) & set(sessions)

    daily = closes.pct_change(fill_method=None).loc[sessions[1:]]
    average = (1 + daily.where(daily > -SPLIT_JUMP).mean(axis=1)).prod() - 1
    final = log["portfolio_value"].iloc[-1] / state["initial_capital"] - 1
    closed = pd.DataFrame([t for t in state["trade_log"] if "exit_price" in t])

    print(f"First paper portfolio, {start} to {end}")
    print(f"  Return after modelled costs        {final:+.2%}")
    print(f"  Average of the same stock list     {average:+.2%}")
    print(f"  Sessions with a pipeline run       {len(run_days)} of {len(sessions)}")
    print(f"  Closed trades / share profitable   {len(closed)} / {(closed['pnl'] > 0).mean():.1%}")
    print(f"  Longest holding period             {closed['days_held'].max()} days")


def check_model(prices: pd.DataFrame, closes: pd.DataFrame) -> None:
    columns = json.loads((MODELS / "feature_cols.json").read_text())
    print("\nDeployed models")
    models = {}
    for name in ("trending", "ranging", "crisis"):
        with open(MODELS / f"xgb_{name}.pkl", "rb") as f:
            models[name] = pickle.load(f)
        weight = dict(zip(columns, models[name].feature_importances_))
        sentiment = sum(v for k, v in weight.items() if "sentiment" in k)
        print(f"  {name:9s} trees used: {models[name].best_iteration + 1:3d}   "
              f"total importance of sentiment features: {sentiment:.3f}")

    daily = closes.pct_change(fill_method=None)
    has_jump = (daily < -SPLIT_JUMP).astype(int).shift(-1).rolling(HORIZON).max()
    outcome = (closes.shift(-HORIZON) / closes - 1).mask(has_jump.shift(1 - HORIZON) > 0)

    scored = []
    for day in closes.index[closes.index > MODEL_COMMITTED][:-HORIZON]:
        history = prices[(prices["date"] <= day)
                         & (prices["date"] > day - pd.Timedelta(days=120))]
        today = history[history["date"] == day]
        history = history[history["symbol"].isin(
            today.loc[today["close"].between(50, 5000), "symbol"])]
        features = compute_cross_sectional_features(
            compute_price_features(history)
            .merge(compute_volume_features(history), on="symbol", how="left")
            .merge(compute_technical_features(history), on="symbol", how="left"))
        # Every sentiment feature has zero importance, so 0 gives the same prediction.
        table = features.reindex(columns=columns).fillna(0)
        scored.append(pd.DataFrame({
            "date": day,
            "prob_up": models["trending"].predict_proba(table.values)[:, 1],
            "ret": outcome.loc[day].reindex(features["symbol"]).to_numpy(),
        }))
    result = pd.concat(scored).dropna()
    up = result["ret"] > 0
    ic = result.groupby("date").apply(
        lambda g: g["prob_up"].corr(g["ret"], method="spearman"), include_groups=False)

    print(f"\nTRENDING model on data after its last commit, "
          f"{result['date'].min().date()} to {result['date'].max().date()}")
    print(f"  Predictions / sessions             {len(result)} / {result['date'].nunique()}")
    print(f"  Directional accuracy               {((result['prob_up'] >= 0.5) == up).mean():.1%}")
    print(f"  Best constant guess                {max(up.mean(), 1 - up.mean()):.1%}")
    print(f"  AUC                                {roc_auc_score(up, result['prob_up']):.3f}")
    print(f"  Mean daily rank IC (t-statistic)   {ic.mean():+.3f} ({newey_west_t(ic):.2f})")


if __name__ == "__main__":
    logger.remove()
    all_prices = load_prices()
    close_table = all_prices.pivot(index="date", columns="symbol", values="close")
    check_paper_portfolio(close_table)
    check_model(all_prices, close_table)
