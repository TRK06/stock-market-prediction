import pytest
import pandas as pd
import numpy as np
from utils.indicators import (
    compute_sma, compute_ema, compute_rsi, compute_macd, 
    compute_bollinger_bands, compute_atr, compute_obv, 
    compute_stochastic_oscillator, add_all_indicators
)

def test_sma(sample_ohlcv):
    close = sample_ohlcv['Close']
    sma20 = compute_sma(close, 20)
    assert len(sma20) == len(close)
    # The first 19 values should be NaN
    assert sma20.iloc[18] != sma20.iloc[18]  # NaN
    assert not np.isnan(sma20.iloc[19])

def test_ema(sample_ohlcv):
    close = sample_ohlcv['Close']
    ema12 = compute_ema(close, 12)
    assert len(ema12) == len(close)
    assert not np.isnan(ema12.iloc[0]) # EMA starts immediately

def test_rsi(sample_ohlcv):
    close = sample_ohlcv['Close']
    rsi = compute_rsi(close, 14)
    assert len(rsi) == len(close)
    # RSI values should be bound between 0 and 100
    assert rsi.min() >= 0
    assert rsi.max() <= 100

def test_macd(sample_ohlcv):
    close = sample_ohlcv['Close']
    macd, signal, hist = compute_macd(close)
    assert len(macd) == len(close)
    assert len(signal) == len(close)
    assert len(hist) == len(close)
    # Check relationship
    assert np.allclose(hist.fillna(0), (macd - signal).fillna(0))

def test_bollinger_bands(sample_ohlcv):
    close = sample_ohlcv['Close']
    upper, middle, lower = compute_bollinger_bands(close, window=20)
    assert len(upper) == len(close)
    # Upper band should be greater than lower band
    valid_idx = 20
    assert (upper.iloc[valid_idx:] > lower.iloc[valid_idx:]).all()

def test_atr(sample_ohlcv):
    atr = compute_atr(sample_ohlcv, window=14)
    assert len(atr) == len(sample_ohlcv)
    # ATR should be positive
    assert (atr.dropna() > 0).all()

def test_obv(sample_ohlcv):
    obv = compute_obv(sample_ohlcv)
    assert len(obv) == len(sample_ohlcv)
    assert obv.dtype in [np.float64, np.int64]

def test_stochastic_oscillator(sample_ohlcv):
    k, d = compute_stochastic_oscillator(sample_ohlcv)
    assert len(k) == len(sample_ohlcv)
    assert len(d) == len(sample_ohlcv)
    assert k.min() >= 0
    assert k.max() <= 100

def test_add_all_indicators(sample_ohlcv):
    df_with_inds = add_all_indicators(sample_ohlcv)
    assert 'SMA_20' in df_with_inds.columns
    assert 'RSI_14' in df_with_inds.columns
    assert 'MACD' in df_with_inds.columns
    assert 'BB_Upper' in df_with_inds.columns
    assert 'ATR_14' in df_with_inds.columns
    assert 'OBV' in df_with_inds.columns
    assert 'Stoch_K' in df_with_inds.columns
