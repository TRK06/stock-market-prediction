import pytest
import pandas as pd
import numpy as np

@pytest.fixture
def sample_ohlcv():
    """
    Fixture generating 100 days of mock stock OHLCV data.
    """
    np.random.seed(42)
    dates = pd.date_range(start='2026-01-01', periods=100, freq='D')
    
    # Generate random walk for close price starting at 100
    close = 100.0 + np.cumsum(np.random.normal(0.1, 1.5, 100))
    high = close + np.abs(np.random.normal(1.0, 0.5, 100))
    low = close - np.abs(np.random.normal(1.0, 0.5, 100))
    open_val = close + np.random.normal(0, 0.5, 100)
    volume = np.random.randint(10000, 500000, 100)
    
    # Adjust boundaries
    high = np.maximum(high, np.maximum(open_val, close))
    low = np.minimum(low, np.minimum(open_val, close))
    
    df = pd.DataFrame({
        'Open': open_val,
        'High': high,
        'Low': low,
        'Close': close,
        'Volume': volume
    }, index=dates)
    
    return df
