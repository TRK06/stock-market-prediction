import pandas as pd
import numpy as np

def compute_sma(series, window):
    """
    Compute Simple Moving Average.
    """
    return series.rolling(window=window).mean()

def compute_ema(series, window):
    """
    Compute Exponential Moving Average.
    """
    return series.ewm(span=window, adjust=False).mean()

def compute_rsi(series, window=14):
    """
    Compute Relative Strength Index (RSI) using Wilder's smoothing technique.
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    # Wilder's smoothed moving average (equivalent to EMA with alpha = 1 / window)
    avg_gain = gain.ewm(alpha=1/window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/window, adjust=False).mean()
    
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)  # Return neutral 50 for NaN values

def compute_macd(series, fast=12, slow=26, signal=9):
    """
    Compute Moving Average Convergence Divergence (MACD).
    """
    ema_fast = compute_ema(series, fast)
    ema_slow = compute_ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    macd_hist = macd_line - signal_line
    return macd_line, signal_line, macd_hist

def compute_bollinger_bands(series, window=20, num_std=2):
    """
    Compute Bollinger Bands (Upper, Middle, Lower).
    """
    middle_band = compute_sma(series, window)
    std = series.rolling(window=window).std()
    upper_band = middle_band + (std * num_std)
    lower_band = middle_band - (std * num_std)
    return upper_band, middle_band, lower_band

def compute_atr(df, window=14):
    """
    Compute Average True Range (ATR).
    """
    high = df['High']
    low = df['Low']
    close = df['Close']
    
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    # Wilder's smoothed moving average for ATR
    atr = tr.ewm(alpha=1/window, adjust=False).mean()
    return atr

def compute_obv(df):
    """
    Compute On-Balance Volume (OBV).
    """
    close = df['Close']
    volume = df['Volume']
    
    # Calculate daily changes
    close_diff = close.diff()
    
    # Create directional mask: 1 if close up, -1 if close down, 0 if flat
    direction = np.sign(close_diff).fillna(0)
    
    # OBV is cumulative sum of volume * direction
    obv = (volume * direction).cumsum()
    return obv

def compute_stochastic_oscillator(df, window=14, d_window=3):
    """
    Compute Stochastic Oscillator (%K and %D).
    """
    close = df['Close']
    high = df['High']
    low = df['Low']
    
    low_min = low.rolling(window=window).min()
    high_max = high.rolling(window=window).max()
    
    k_percent = 100 * ((close - low_min) / (high_max - low_min).replace(0, np.nan))
    # Replace NaN values (when high_max == low_min) with 50 (neutral)
    k_percent = k_percent.fillna(50)
    d_percent = k_percent.rolling(window=d_window).mean().fillna(50)
    
    return k_percent, d_percent

def add_all_indicators(df):
    """
    Add all technical indicators to the DataFrame.
    Assumes df has 'Open', 'High', 'Low', 'Close', 'Volume' columns.
    """
    df = df.copy()
    
    # Trend Indicators
    df['SMA_20'] = compute_sma(df['Close'], 20)
    df['SMA_50'] = compute_sma(df['Close'], 50)
    df['EMA_12'] = compute_ema(df['Close'], 12)
    df['EMA_26'] = compute_ema(df['Close'], 26)
    
    # Momentum Indicators
    df['RSI_14'] = compute_rsi(df['Close'], 14)
    
    # MACD
    macd, signal, hist = compute_macd(df['Close'])
    df['MACD'] = macd
    df['MACD_Signal'] = signal
    df['MACD_Hist'] = hist
    
    # Volatility Indicators
    bb_upper, bb_middle, bb_lower = compute_bollinger_bands(df['Close'])
    df['BB_Upper'] = bb_upper
    df['BB_Middle'] = bb_middle
    df['BB_Lower'] = bb_lower
    df['ATR_14'] = compute_atr(df, 14)
    
    # Volume Indicators
    df['OBV'] = compute_obv(df)
    
    # Stochastic Oscillator
    stoch_k, stoch_d = compute_stochastic_oscillator(df)
    df['Stoch_K'] = stoch_k
    df['Stoch_D'] = stoch_d
    
    # Add returns features
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility_20d'] = df['Daily_Return'].rolling(window=20).std()
    
    return df
