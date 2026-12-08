import numpy as np
import pandas as pd
import yfinance as yf

from utils.nifty50 import get_nifty50_sector_map

# Cache for sector information to avoid slow/repeated API calls
SECTOR_CACHE = {
    'AAPL': 'Technology',
    'MSFT': 'Technology',
    'GOOGL': 'Communication Services',
    'AMZN': 'Consumer Cyclical',
    'TSLA': 'Consumer Cyclical',
    'NVDA': 'Technology',
    'META': 'Communication Services',
    'JPM': 'Financial Services',
    'V': 'Financial Services',
    'DIS': 'Communication Services',
    'NFLX': 'Communication Services',
    'KO': 'Consumer Defensive',
    'PEP': 'Consumer Defensive',
    'WMT': 'Consumer Defensive',
    'XOM': 'Energy',
    'CVX': 'Energy',
}
# Merge all NIFTY 50 sectors
SECTOR_CACHE.update(get_nifty50_sector_map())

def get_ticker_sector(ticker):
    """
    Retrieve stock sector, caching results to avoid repeated network hits.
    Supports NIFTY 50 tickers with or without .NS suffix.
    """
    ticker = ticker.upper().strip()
    if ticker in SECTOR_CACHE:
        return SECTOR_CACHE[ticker]
    
    bare = ticker.replace('.NS', '').replace('.BO', '')
    if bare in SECTOR_CACHE:
        return SECTOR_CACHE[bare]
    
    try:
        t_info = yf.Ticker(ticker).info
        sector = t_info.get('sector', 'Other')
        SECTOR_CACHE[ticker] = sector
        return sector
    except Exception:
        # Fallback to Other
        return 'Other'

def calculate_risk_score(df):
    """
    Calculate a normalized risk score from 1 to 10 based on historical volatility.
    - Volatility is computed as the standard deviation of daily returns over the last 60 trading days (annualised).
    - Risk classifications:
        - Low Risk (1-3): Annualised Volatility < 15%
        - Medium Risk (4-7): Annualised Volatility between 15% and 30%
        - High Risk (8-10): Annualised Volatility > 30%
    """
    if 'Daily_Return' not in df.columns:
        df['Daily_Return'] = df['Close'].pct_change()
        
    # Get last 60 days of returns (approx. 3 months)
    recent_returns = df['Daily_Return'].tail(60).dropna()
    
    if len(recent_returns) < 10:
        # Fallback if there isn't enough data
        return 5.0, "Medium Risk"
        
    daily_vol = recent_returns.std()
    annualized_vol = daily_vol * np.sqrt(252)
    
    # Scale annualized volatility (from 0 to 0.5+) to a 1-10 range
    # 0.12 vol -> 2.4 (Low)
    # 0.24 vol -> 4.8 (Medium)
    # 0.40 vol -> 8.0 (High)
    risk_score = np.clip(annualized_vol * 20, 1.0, 10.0)
    risk_score = round(float(risk_score), 1)
    
    if annualized_vol < 0.15:
        category = "Low Risk"
    elif annualized_vol < 0.30:
        category = "Medium Risk"
    else:
        category = "High Risk"
        
    return risk_score, category

def suggest_portfolio(ticker_signals, historical_data_dict):
    """
    Suggest portfolio diversification weights for a set of tickers.
    Parameters:
        - ticker_signals: dict matching ticker to prediction signal: { 'AAPL': 'BUY', 'MSFT': 'HOLD', 'TSLA': 'SELL' }
        - historical_data_dict: dict matching ticker to its DataFrame
    
    Algorithm:
        - Filter out SELL recommendations.
        - Allocate weights based on recommendation strength (BUY gets 2x weight factor, HOLD gets 1x weight factor).
        - Apply Inverse Volatility weighting to favor less volatile assets.
        - Group and aggregate allocations by Sector to show diversification.
    """
    valid_tickers = [t for t, sig in ticker_signals.items() if sig in ['BUY', 'HOLD']]
    
    if not valid_tickers:
        return {
            'portfolio': [],
            'sector_breakdown': {},
            'message': "No BUY or HOLD recommendations available to build a portfolio."
        }
        
    # Calculate inverse volatility for each ticker
    vol_weights = {}
    signal_multipliers = {}
    
    for t in valid_tickers:
        df = historical_data_dict[t]
        if 'Daily_Return' not in df.columns:
            df['Daily_Return'] = df['Close'].pct_change()
            
        recent_vol = df['Daily_Return'].tail(60).std()
        # Fallback standard vol if std is NaN or 0
        if pd.isna(recent_vol) or recent_vol == 0:
            recent_vol = 0.02
            
        vol_weights[t] = 1.0 / recent_vol
        signal_multipliers[t] = 2.0 if ticker_signals[t] == 'BUY' else 1.0
        
    # Raw weight = inverse vol * signal multiplier
    raw_weights = {t: vol_weights[t] * signal_multipliers[t] for t in valid_tickers}
    total_raw_weight = sum(raw_weights.values())
    
    # Normalise weights
    allocations = []
    sector_breakdown = {}
    
    for t in valid_tickers:
        weight = raw_weights[t] / total_raw_weight
        sector = get_ticker_sector(t)
        
        allocations.append({
            'ticker': t,
            'signal': ticker_signals[t],
            'sector': sector,
            'weight': round(float(weight) * 100, 2)
        })
        
        sector_breakdown[sector] = sector_breakdown.get(sector, 0.0) + (weight * 100)
        
    # Round sector breakdown values
    sector_breakdown = {sec: round(val, 2) for sec, val in sector_breakdown.items()}
    
    # Sort portfolio allocations by weight descending
    allocations = sorted(allocations, key=lambda x: x['weight'], reverse=True)
    
    return {
        'portfolio': allocations,
        'sector_breakdown': sector_breakdown,
        'message': "Portfolio suggested using Inverse-Volatility weighting (Risk Parity) scaled by recommendation strength."
    }
