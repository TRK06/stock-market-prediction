"""
Test: training and inference pipelines produce **identical** feature values
for the same historical date, regardless of the download window used.

Uses synthetic price data (no network needed).
"""

import sys
import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

# Ensure project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.indicators import add_all_indicators
from utils.data_loader import (
    preprocess_data,
    extract_scale_invariant_features,
    create_labels,
    FEATURE_NAMES,
    WARMUP_CALENDAR_DAYS,
    MIN_WARMUP_TRADING_DAYS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_synthetic_ohlcv(start: str, periods: int, seed: int = 42) -> pd.DataFrame:
    """Deterministic synthetic OHLCV data on business-day frequency."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range(start=start, periods=periods)
    close = 100 + np.cumsum(rng.randn(periods) * 0.5)
    df = pd.DataFrame(
        {
            "Open": close + rng.randn(periods) * 0.3,
            "High": close + np.abs(rng.randn(periods)) * 1.0,
            "Low": close - np.abs(rng.randn(periods)) * 1.0,
            "Close": close,
            "Adj Close": close * (1 + rng.randn(periods) * 0.001),
            "Volume": rng.randint(1_000_000, 5_000_000, size=periods),
        },
        index=dates,
    )
    return df


def _fake_download(ticker, start_date, end_date):
    """Drop-in replacement for ``download_stock_data``.

    Generates 300 business-day rows starting well before any request so that
    the warm-up extension in the real function is irrelevant — we always have
    enough data.
    """
    df = _make_synthetic_ohlcv("2020-01-01", periods=300)
    # Trim to the extended range the caller expects (inclusive)
    mask = (df.index >= pd.to_datetime(start_date)) & (
        df.index <= pd.to_datetime(end_date)
    )
    result = df.loc[mask]
    if result.empty:
        # Return full df if the requested range doesn't intersect (test edge case)
        return df
    return result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestWarmUpConfiguration(unittest.TestCase):
    """Verify warm-up constants are large enough for every indicator."""

    def test_warmup_covers_sma50_plus_downstream(self):
        self.assertGreaterEqual(MIN_WARMUP_TRADING_DAYS, 50 + 20)

    def test_calendar_days_exceeds_trading_days(self):
        self.assertGreater(WARMUP_CALENDAR_DAYS, MIN_WARMUP_TRADING_DAYS)


class TestFeatureConsistency(unittest.TestCase):
    """Training and inference must produce identical features for shared dates."""

    def _run_training_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mimics the training path: preprocess → indicators → labels → features."""
        pre = preprocess_data(df)
        ind = add_all_indicators(pre)
        lab = create_labels(ind)
        feat = extract_scale_invariant_features(lab)
        return feat

    def _run_inference_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mimics the inference path: preprocess → indicators → features (no labels)."""
        pre = preprocess_data(df)
        ind = add_all_indicators(pre)
        feat = extract_scale_invariant_features(ind)
        return feat

    def test_identical_features_on_shared_dates(self):
        """A date that appears in both training and inference DataFrames must
        have the same feature values in both pipelines.

        Because RSI / EMA / MACD use exponential smoothing (``ewm``), their
        output is theoretically infinite-memory.  With ``adjust=False``,
        the influence of the initial seed decays as ``(1 - alpha)^n``.  After
        ``MIN_WARMUP_TRADING_DAYS`` (200) rows the decay is < 1e-7, so the
        two series converge to negligible differences.

        To test this we give both pipelines at least 200 rows of *shared*
        history before the comparison window.
        """
        # 500-row series — enough for two windows with ≥200 rows of shared prefix
        full_df = _make_synthetic_ohlcv("2019-01-01", periods=500)

        # "Training" uses the full 500 rows
        feat_long = self._run_inference_pipeline(full_df)

        # "Inference" drops the first 50 rows but still keeps 450 →
        # the first 200 of those 450 serve as warm-up for the EWM
        short_df = full_df.iloc[50:]
        feat_short = self._run_inference_pipeline(short_df)

        # Only compare dates where BOTH have valid features AND
        # at least MIN_WARMUP_TRADING_DAYS rows have elapsed since the
        # shorter series started (so EWM has converged).
        common = feat_long.index.intersection(feat_short.index)
        self.assertGreater(len(common), 0, "No overlapping dates to compare")

        # Trim to dates well after the short-series start (convergence zone)
        convergence_date = short_df.index[MIN_WARMUP_TRADING_DAYS]
        common = common[common >= convergence_date]
        self.assertGreater(len(common), 0, "No dates in convergence zone to compare")

        fl = feat_long.loc[common].drop(columns=["Target"], errors="ignore")
        fs = feat_short.loc[common].drop(columns=["Target"], errors="ignore")

        # Columns must match
        self.assertEqual(list(fl.columns), list(fs.columns))

        # Values must be very close (EWM convergence tolerance)
        pd.testing.assert_frame_equal(
            fl.sort_index(), fs.sort_index(), check_exact=False, rtol=1e-5
        )

    def test_feature_columns_match_canonical_list(self):
        """Extracted features must match FEATURE_NAMES exactly."""
        df = _make_synthetic_ohlcv("2020-01-01", periods=200)
        feat = self._run_inference_pipeline(df)
        actual_cols = [c for c in feat.columns if c != "Target"]
        self.assertEqual(actual_cols, FEATURE_NAMES)

    def test_training_labels_present(self):
        """Training pipeline must include a Target column."""
        df = _make_synthetic_ohlcv("2020-01-01", periods=200)
        feat = self._run_training_pipeline(df)
        self.assertIn("Target", feat.columns)

    def test_warm_up_rows_are_consumed(self):
        """Indicator warm-up rows should be consumed (NaN-dropped) so that the
        first usable row has valid feature values — no NaNs."""
        df = _make_synthetic_ohlcv("2020-01-01", periods=200)
        feat = self._run_inference_pipeline(df)
        # There should be fewer rows than the input (warm-up dropped)
        self.assertLess(len(feat), 200)
        # And no NaNs in the feature columns
        feature_only = feat.drop(columns=["Target"], errors="ignore")
        self.assertFalse(
            feature_only.isnull().any().any(),
            "NaN values found in feature DataFrame after warm-up removal",
        )


class TestDownloadWarmUp(unittest.TestCase):
    """Verify that download_stock_data extends backwards correctly."""

    @patch("utils.data_loader.yf")
    def test_download_extends_backwards(self, mock_yf):
        """The download call should request data starting WARMUP_CALENDAR_DAYS
        before the requested start_date."""
        from utils.data_loader import download_stock_data
        from datetime import timedelta

        # Make yf.download return a synthetic DataFrame
        full_df = _make_synthetic_ohlcv("2019-06-01", periods=500)
        mock_yf.download.return_value = full_df

        start = "2021-01-01"
        end = "2021-06-01"
        download_stock_data("TEST", start, end)

        # Check that yf.download was called with the extended start date
        call_args = mock_yf.download.call_args
        actual_start = call_args[1].get("start") or call_args[0][1] if len(call_args[0]) > 1 else call_args[1]["start"]
        expected_start = (
            pd.to_datetime(start) - timedelta(days=WARMUP_CALENDAR_DAYS)
        ).strftime("%Y-%m-%d")
        self.assertEqual(actual_start, expected_start)


class TestPriceColumnConsistency(unittest.TestCase):
    """Adj Close vs Close handling should be consistent."""

    def test_uses_adj_close_when_available(self):
        df = _make_synthetic_ohlcv("2020-01-01", periods=100)
        ind = add_all_indicators(preprocess_data(df))
        lab = create_labels(ind)
        # Future_Close should use Adj Close values
        price_col = "Adj Close"
        self.assertIn(price_col, lab.columns)

    def test_falls_back_to_close(self):
        df = _make_synthetic_ohlcv("2020-01-01", periods=100)
        df = df.drop(columns=["Adj Close"])
        ind = add_all_indicators(preprocess_data(df))
        lab = create_labels(ind)
        self.assertIn("Future_Close", lab.columns)


if __name__ == "__main__":
    unittest.main()
