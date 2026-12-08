import pytest
import pandas as pd
import numpy as np
from utils.data_loader import preprocess_data, create_labels, extract_scale_invariant_features
from utils.indicators import add_all_indicators

def test_preprocess_data():
    # Setup test data with duplicates and NaNs
    dates = pd.DatetimeIndex(['2026-01-01', '2026-01-01', '2026-01-02', '2026-01-03'])
    df = pd.DataFrame({
        'Open': [100.0, 100.0, np.nan, 102.0],
        'Close': [101.0, 101.0, 101.5, 103.0]
    }, index=dates)
    
    clean_df = preprocess_data(df)
    
    # 1. No duplicates
    assert len(clean_df) == 3
    # 2. NaNs filled
    assert not clean_df.isna().any().any()
    assert clean_df.loc['2026-01-02', 'Open'] == 100.0  # Forward fill

def test_create_labels(sample_ohlcv):
    # For a synthetic dataset, let's inject big returns to test buy/sell labels
    df = sample_ohlcv.copy()
    
    # Force a BUY return (+5% in 5 days) at index 10
    # future return: (Close_t+5 - Close_t) / Close_t
    df.loc[df.index[15], 'Close'] = df.loc[df.index[10], 'Close'] * 1.05
    
    # Force a SELL return (-5% in 5 days) at index 20
    df.loc[df.index[25], 'Close'] = df.loc[df.index[20], 'Close'] * 0.94
    
    labeled_df = create_labels(df, horizon=5, buy_threshold=0.03, sell_threshold=-0.03)
    
    assert 'Target' in labeled_df.columns
    assert 'Future_Return' in labeled_df.columns
    
    # The length should be shorter by the horizon (5 days)
    assert len(labeled_df) == len(sample_ohlcv) - 5
    
    # Confirm classes present
    unique_labels = labeled_df['Target'].unique()
    assert 1 in unique_labels  # HOLD should be there
    
    # Check BUY (2) mapping
    buy_rows = labeled_df[labeled_df['Target'] == 2]
    assert (buy_rows['Future_Return'] > 0.03).all()
    
    # Check SELL (0) mapping
    sell_rows = labeled_df[labeled_df['Target'] == 0]
    assert (sell_rows['Future_Return'] < -0.03).all()

def test_extract_scale_invariant_features(sample_ohlcv):
    df_with_inds = add_all_indicators(sample_ohlcv)
    labeled_df = create_labels(df_with_inds, horizon=5, buy_threshold=0.03, sell_threshold=-0.03)
    features_df = extract_scale_invariant_features(labeled_df)
    
    # Target should be preserved
    assert 'Target' in features_df.columns
    # Scaled features should be generated
    assert 'Close_to_SMA20' in features_df.columns
    assert 'Close_to_BBMiddle' in features_df.columns
    assert 'MACD_scaled' in features_df.columns
    assert 'ATR_scaled' in features_df.columns
    assert 'OBV_zscore' in features_df.columns
    
    # Raw Close / Open / High / Volume should NOT be present
    assert 'Close' not in features_df.columns
    assert 'Volume' not in features_df.columns
    
    # Check that there are no NaNs in features
    assert not features_df.isna().any().any()
