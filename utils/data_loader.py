"""
Data loading, preprocessing, labeling, and feature extraction for stock prediction.

This module centralises all data-related logic so that both training
(``train.py``) and inference (``predict.py``) share the same pipeline.
"""

import os
import hashlib
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from utils.indicators import add_all_indicators

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration – Warm-up & look-back
# ---------------------------------------------------------------------------
# Indicator look-back audit (trading days):
#   SMA_50            → 50  (simple rolling – needs exactly 50 rows)
#   EMA_26            → 26  (exponential; technically infinite memory,
#                            but ~8×span rows make initial-seed influence < 1e-7)
#   RSI_14 (Wilder)   → 14  (EWM alpha=1/14; ~100 rows for convergence)
#   MACD (26+9)       → 35  (EMA-26 + signal-9; longest EWM chain)
#   Bollinger (20)    → 20  (SMA + rolling std)
#   ATR_14 (Wilder)   → 14  (EWM alpha=1/14)
#   OBV               →  1  (cumulative – depends on full history, but is
#                            normalised via z-score in feature extraction)
#   Stochastic (14+3) → 17  (rolling min/max + rolling mean)
#   Daily_Return      →  1  (pct_change)
#   Volatility_20d    → 20  (rolling std of Daily_Return)
#   OBV z-score       → 20  (rolling mean & std in feature extraction)
#
# The binding constraint for **exponential** indicators (RSI, EMA, ATR, MACD)
# is convergence, not window size.  With adjust=False the EWM seed value
# decays as (1-α)^n.  For RSI/ATR (α=1/14) that decay factor drops below
# 1e-7 after ~100 rows.  For EMA-26 (α≈0.074) it needs ~130 rows.
# The MACD signal line (EMA-9 of MACD) adds another ~60 rows on top.
#
# We therefore set a **minimum warm-up of 200 trading days** which gives all
# EWM-based indicators enough history to converge regardless of initial seed.
# The SMA_50 + downstream rolling (20) only needs 70 rows, well within 200.

MAX_INDICATOR_WINDOW = 50          # longest single-indicator rolling window
DOWNSTREAM_ROLLING_WINDOW = 20     # OBV z-score & Volatility_20d in feature extraction
EWM_CONVERGENCE_ROWS = 200         # trading days for all EWM indicators to converge
DEFAULT_HORIZON = 5                # default label look-ahead (trading days)

MIN_WARMUP_TRADING_DAYS = max(
    MAX_INDICATOR_WINDOW + DOWNSTREAM_ROLLING_WINDOW + 10,  # 80 (rolling)
    EWM_CONVERGENCE_ROWS,                                    # 200 (exponential)
)  # → 200 trading days

# Convert trading days → approximate calendar days (×1.5 for weekends + holidays)
WARMUP_CALENDAR_DAYS = int(MIN_WARMUP_TRADING_DAYS * 1.5)  # ≈ 300 calendar days

# ---------------------------------------------------------------------------
# On-disk cache for raw downloads
# ---------------------------------------------------------------------------
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------------------
def download_stock_data(ticker: str, start_date, end_date):
    """Download historical OHLCV data with automatic warm-up extension.

    The function prepends ``WARMUP_CALENDAR_DAYS`` of extra history before
    *start_date* so that every technical indicator has enough data to produce
    valid values from *start_date* onward.  A simple file-based cache avoids
    redundant downloads when the same ticker + date range is requested again.

    Parameters
    ----------
    ticker : str
        Yahoo-Finance ticker symbol (e.g. ``"RELIANCE.NS"``).
    start_date : str or datetime-like
        First date of *usable* data (warm-up rows are prepended automatically).
    end_date : str or datetime-like
        End date (inclusive-ish; yfinance treats it as exclusive).

    Returns
    -------
    pd.DataFrame
        Raw OHLCV DataFrame indexed by date, covering warm-up + usable range.

    Raises
    ------
    ValueError
        If yfinance returns an empty DataFrame.
    """
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    # Extend backwards for indicator warm-up
    warmup_start_dt = start_dt - timedelta(days=WARMUP_CALENDAR_DAYS)
    warmup_start_str = warmup_start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    # ----- Cache lookup -----
    cache_key = hashlib.sha256(
        f"{ticker}_{warmup_start_str}_{end_str}".encode()
    ).hexdigest()
    cache_path = os.path.join(CACHE_DIR, f"{cache_key}.parquet")

    if os.path.exists(cache_path):
        try:
            cached_df = pd.read_parquet(cache_path)
            if not cached_df.empty:
                logger.info("[Cache HIT] %s  (%s → %s)", ticker, warmup_start_str, end_str)
                return cached_df
        except Exception:
            logger.warning("[Cache] Corrupt cache for %s – re-downloading.", ticker)

    # ----- Download from yfinance -----
    logger.info("Downloading %s  (%s → %s) …", ticker, warmup_start_str, end_str)
    try:
        df = yf.download(ticker, start=warmup_start_str, end=end_str, progress=False)
    except Exception as exc:
        logger.error("yfinance download failed for %s: %s", ticker, exc)
        raise

    if df is None or df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}' "
                         f"({warmup_start_str} → {end_str}).")

    # Flatten MultiIndex columns (yfinance may return them for single tickers too)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    # Persist to cache
    try:
        df.to_parquet(cache_path)
    except Exception:
        logger.warning("Failed to write cache for %s – continuing without cache.", ticker)

    return df


# ---------------------------------------------------------------------------
# 2. Preprocess
# ---------------------------------------------------------------------------
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw OHLCV data: de-duplicate index, forward-fill gaps."""
    df = df.copy()
    df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index()
    df = df.ffill().bfill()
    return df


# ---------------------------------------------------------------------------
# 3. Labels / Target
# ---------------------------------------------------------------------------
def create_labels(
    df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    buy_threshold: float = 0.02,
    sell_threshold: float = -0.02,
) -> pd.DataFrame:
    """Generate BUY / HOLD / SELL labels from future returns.

    Formula::

        Future_Return = (Future_Price / Current_Price) - 1

    * BUY  (2): Future_Return > buy_threshold
    * SELL (0): Future_Return < sell_threshold
    * HOLD (1): otherwise

    Rows without a valid future outcome are dropped.
    """
    df = df.copy()
    price_col = "Adj Close" if "Adj Close" in df.columns else "Close"

    df["Future_Close"] = df[price_col].shift(-horizon)
    df["Future_Return"] = (df["Future_Close"] - df[price_col]) / df[price_col]

    conditions = [
        df["Future_Return"] > buy_threshold,
        df["Future_Return"] < sell_threshold,
    ]
    df["Target"] = np.select(conditions, [2, 0], default=1)

    df = df.dropna(subset=["Future_Return"])
    return df


# ---------------------------------------------------------------------------
# 4. Scale-invariant feature extraction
# ---------------------------------------------------------------------------
# Canonical ordered list of ML features (no Target).
FEATURE_NAMES = [
    "RSI_14",
    "Stoch_K",
    "Stoch_D",
    "Daily_Return",
    "Volatility_20d",
    "Close_to_SMA20",
    "Close_to_SMA50",
    "Close_to_EMA12",
    "Close_to_EMA26",
    "Close_to_BBMiddle",
    "BB_Width",
    "BB_Position",
    "MACD_scaled",
    "MACD_Signal_scaled",
    "MACD_Hist_scaled",
    "ATR_scaled",
    "OBV_zscore",
]


def extract_scale_invariant_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive scale-invariant features from an indicator DataFrame.

    Returns a DataFrame whose columns are exactly ``FEATURE_NAMES`` (plus
    ``Target`` if present in *df*).
    """
    df = df.copy()
    features = pd.DataFrame(index=df.index)

    if "Target" in df.columns:
        features["Target"] = df["Target"]

    # Already scale-invariant
    features["RSI_14"] = df["RSI_14"]
    features["Stoch_K"] = df["Stoch_K"]
    features["Stoch_D"] = df["Stoch_D"]
    features["Daily_Return"] = df["Daily_Return"]
    features["Volatility_20d"] = df["Volatility_20d"]

    # Ratios
    features["Close_to_SMA20"] = (df["Close"] - df["SMA_20"]) / df["SMA_20"]
    features["Close_to_SMA50"] = (df["Close"] - df["SMA_50"]) / df["SMA_50"]
    features["Close_to_EMA12"] = (df["Close"] - df["EMA_12"]) / df["EMA_12"]
    features["Close_to_EMA26"] = (df["Close"] - df["EMA_26"]) / df["EMA_26"]

    # Bollinger Bands
    features["Close_to_BBMiddle"] = (df["Close"] - df["BB_Middle"]) / df["BB_Middle"]
    features["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Middle"]
    bb_range = (df["BB_Upper"] - df["BB_Lower"]).replace(0, np.nan)
    features["BB_Position"] = ((df["Close"] - df["BB_Lower"]) / bb_range).fillna(0.5)

    # MACD scaled by price
    features["MACD_scaled"] = df["MACD"] / df["Close"]
    features["MACD_Signal_scaled"] = df["MACD_Signal"] / df["Close"]
    features["MACD_Hist_scaled"] = df["MACD_Hist"] / df["Close"]

    # ATR scaled by price
    features["ATR_scaled"] = df["ATR_14"] / df["Close"]

    # OBV z-score (20-day rolling)
    obv_ma = df["OBV"].rolling(window=20).mean()
    obv_std = df["OBV"].rolling(window=20).std().replace(0, np.nan)
    features["OBV_zscore"] = ((df["OBV"] - obv_ma) / obv_std).fillna(0)

    features = features.dropna()
    return features


def validate_feature_schema(df: pd.DataFrame, expected: list[str] | None = None):
    """Raise if *df* columns don't match the expected feature list."""
    expected = expected or FEATURE_NAMES
    actual = [c for c in df.columns if c != "Target"]
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    if missing or extra:
        raise ValueError(
            f"Feature schema mismatch.\n"
            f"  Missing: {sorted(missing) if missing else '∅'}\n"
            f"  Extra:   {sorted(extra) if extra else '∅'}"
        )


# ---------------------------------------------------------------------------
# 5. End-to-end convenience
# ---------------------------------------------------------------------------
def get_prepared_data(
    ticker: str,
    start_date,
    end_date,
    horizon: int = DEFAULT_HORIZON,
    buy_threshold: float = 0.02,
    sell_threshold: float = -0.02,
):
    """Full pipeline: download → preprocess → indicators → labels → features.

    Parameters
    ----------
    ticker, start_date, end_date : see ``download_stock_data``.
    horizon, buy_threshold, sell_threshold : see ``create_labels``.

    Returns
    -------
    feature_df : pd.DataFrame
        Scale-invariant features with ``Target`` column.
    indicators_df : pd.DataFrame
        Full indicator DataFrame (useful for charting / risk analysis).
    """
    raw_df = download_stock_data(ticker, start_date, end_date)
    preprocessed_df = preprocess_data(raw_df)
    indicators_df = add_all_indicators(preprocessed_df)
    labeled_df = create_labels(indicators_df, horizon, buy_threshold, sell_threshold)
    feature_df = extract_scale_invariant_features(labeled_df)
    return feature_df, indicators_df
