import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union
import asyncio
import psutil
import gc

from utils.data_loader import get_prepared_data, preprocess_data, extract_scale_invariant_features
from utils.indicators import add_all_indicators
from utils.portfolio import calculate_risk_score

# Global ticker list for the 50-stock universe
import os
import pandas as pd

def load_tickers_from_csv(csv_path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'annexure-companies.csv')) -> list:
    """Load ticker symbols from the annexure-companies.csv file.
    Returns a list of ticker strings, excluding empty entries.
    """
    try:
        df = pd.read_csv(csv_path)
        # Expect column name 'Ticker'
        if 'Ticker' not in df.columns:
            raise ValueError('Ticker column not found in CSV')
        tickers = df['Ticker'].dropna().astype(str).tolist()
        # Remove duplicates and strip whitespace
        tickers = [t.strip() for t in tickers if t.strip()]
        return tickers
    except Exception as e:
        print(f"[WARN] Failed to load tickers from {csv_path}: {e}")
        return []

# Load tickers dynamically
TRAIN_TICKERS = load_tickers_from_csv()


class DailyProfitProjection:
    """
    Advanced daily profit projection system for 50+ stocks.
    
    Calculates potential daily gains/losses based on current market data,
    prediction confidence, and risk-adjusted targets.
    """
    
    def __init__(self, risk_tolerance: float = 0.05):
        self.current_holdings = {}
        self.daily_prices = {}
        self.risk_tolerance = risk_tolerance
        self.projection_cache = {}
        self.last_update = None
        
    def update_all_prices(self):
        """Update current prices for all 50 stocks"""
        print("Updating prices for 50 stocks...")
        
        try:
            # Download price data for all tickers
            for ticker in TRAIN_TICKERS:
                try:
                    ticker_data = yf.download(ticker, period='1d', progress=False)
                    if not ticker_data.empty:
                        current_price = ticker_data['Close'].iloc[-1]
                        volume = ticker_data['Volume'].iloc[-1]
                        self.daily_prices[ticker] = {
                            'price': current_price,
                            'volume': volume,
                            'timestamp': datetime.now().isoformat()
                        }
                except Exception as e:
                    print(f"  Warning: Could not fetch data for {ticker}: {e}")
                    continue
                    
        except Exception as e:
            print(f"Error updating prices: {e}")
    
    def set_holdings(self, holdings: Dict[str, Tuple[int, float]]):
        """
        Set current holdings.
        
        Args:
            holdings: Dict of ticker -> (quantity, average_price)
        """
        self.current_holdings = holdings
        print(f"Set holdings for {len(holdings)} stocks")
    
    def get_average_entry_price(self, ticker: str) -> float:
        """Get the average entry price for a ticker from holdings"""
        if ticker in self.current_holdings:
            return self.current_holdings[ticker][1]
        return 0.0
    
    def calculate_portfolio_metrics(self) -> Dict:
        """Calculate comprehensive portfolio metrics with profit projections"""
        if not self.current_holdings:
            return self.get_empty_metrics()
        
        # Calculate current portfolio value
        total_value = sum(
            qty * price_data['price'] 
            for ticker, (qty, _) in self.current_holdings.items()
            if ticker in self.daily_prices
        )
        
        cost_basis = sum(
            qty * self.get_average_entry_price(ticker) 
            for ticker, (qty, _) in self.current_holdings.items()
        )
        
        total_pnl = total_value - cost_basis
        total_pnl_percentage = (total_pnl / cost_basis * 100) if cost_basis > 0 else 0
        
        # Calculate daily breakdown with projections
        daily_projection = self.calculate_daily_projection()
        
        return {
            'total_portfolio_value': total_value,
            'cost_basis': cost_basis,
            'total_unrealized_pnl': total_pnl,
            'total_pnl_percentage': total_pnl_percentage,
            'day_change_pct': daily_projection['day_change_pct'],
            'positions_count': len(self.current_holdings),
            'top_performers': daily_projection['top_performers'],
            'bottom_performers': daily_projection['bottom_performers'],
            'risk_metrics': self.calculate_portfolio_risk(),
            'projection_horizon': '1_day',
            'last_updated': datetime.now().isoformat()
        }
    
    def calculate_daily_projection(self) -> Dict:
        """Calculate detailed daily profit/loss projections"""
        projections = {}
        day_change_pct = 0
        
        for ticker, (quantity, avg_price) in self.current_holdings.items():
            if ticker not in self.daily_prices:
                continue
                
            current_price = self.daily_prices[ticker]['price']
            pnl = (current_price - avg_price) * quantity
            pnl_pct = (pnl / (avg_price * quantity) * 100) if avg_price > 0 else 0
            
            projections[ticker] = {
                'quantity': quantity,
                'avg_price': avg_price,
                'current_price': current_price,
                'pnl': pnl,
                'pnl_percentage': pnl_pct,
                'day_change': current_price - avg_price,
                'volume': self.daily_prices[ticker]['volume']
            }
            
            day_change_pct += pnl_pct
        
        # Sort by P&L impact
        sorted_projections = sorted(
            projections.items(),
            key=lambda x: x[1]['pnl'],
            reverse=True
        )
        
        return {
            'projections': dict(sorted_projections),
            'day_change_pct': day_change_pct,
            'top_performers': [
                (ticker, data['pnl']) 
                for ticker, data in sorted_projections[:5]
            ],
            'bottom_performers': [
                (ticker, data['pnl']) 
                for ticker, data in sorted_projections[-5:]
            ],
            'total_positions': len(projections)
        }
    
    def calculate_portfolio_risk(self) -> Dict:
        """Calculate comprehensive portfolio risk metrics"""
        if not self.current_holdings or not self.daily_prices:
            return self.get_default_risk_metrics()
        
        total_value = sum(
            qty * price_data['price']
            for ticker, (qty, _) in self.current_holdings.items()
            if ticker in self.daily_prices
        )
        
        if total_value == 0:
            return self.get_default_risk_metrics()
        
        # Calculate portfolio volatility
        portfolio_volatility = 0
        weight_sum = 0
        
        for ticker, (quantity, _) in self.current_holdings.items():
            if ticker not in self.daily_prices:
                continue
                
            stock_value = quantity * self.daily_prices[ticker]['price']
            stock_volatility = self.estimate_stock_volatility(ticker)
            
            portfolio_volatility += (stock_value / total_value) * stock_volatility
            weight_sum += stock_value / total_value
        
        # Calculate risk score (1-10 scale)
        risk_score = min(10, max(1, portfolio_volatility * 25))
        
        # Determine risk category
        if risk_score <= 3:
            risk_category = 'Low Risk'
            risk_description = 'Stable portfolio with minimal volatility'
        elif risk_score <= 6:
            risk_category = 'Medium Risk'
            risk_description = 'Moderate volatility with balanced opportunities'
        else:
            risk_category = 'High Risk'
            risk_description = 'High volatility with significant potential swings'
        
        return {
            'portfolio_volatility': portfolio_volatility,
            'risk_score': round(risk_score, 1),
            'risk_category': risk_category,
            'risk_description': risk_description,
            'value_at_risk': self.calculate_value_at_risk(total_value, risk_score),
            ' diversification_score': self.calculate_diversification_score(),
            'stress_test_results': self.run_stress_test()
        }
    
    def estimate_stock_volatility(self, ticker: str) -> float:
        """Estimate stock volatility based on available data"""
        # Try to get historical volatility from yfinance
        try:
            ticker_data = yf.download(ticker, period='30d', progress=False)
            if not ticker_data.empty and 'Close' in ticker_data.columns:
                returns = ticker_data['Close'].pct_change().dropna()
                if len(returns) > 10:
                    return returns.std() * np.sqrt(252)  # Annualized
        except:
            pass
        
        # Fallback based on ticker characteristics
        high_volume_tickers = ['AAPL', 'MSFT', 'AMZN', 'TSLA', 'GOOGL']
        low_volume_tickers = ['SmallCap1', 'SmallCap2']
        
        if ticker in high_volume_tickers:
            return 0.25  # 25% annualized volatility
        elif ticker in low_volume_tickers:
            return 0.45  # 45% annualized volatility
        
        return 0.35  # Default medium volatility
    
    def calculate_value_at_risk(self, portfolio_value: float, risk_score: float) -> float:
        """Calculate Value at Risk (VaR) for the portfolio"""
        # VaR based on risk score (1-10 scale)
        # Higher risk scores = higher VaR
        var_percentage = min(0.15, risk_score * 0.015)  # Max 15% VaR
        return portfolio_value * var_percentage
    
    def calculate_diversification_score(self) -> float:
        """Calculate portfolio diversification score (0-100)"""
        if not self.current_holdings:
            return 0.0
        
        # Calculate sector exposure (simple version)
        sectors = {}
        for ticker in self.current_holdings.keys():
            sector = self.get_ticker_sector(ticker)
            sectors[sector] = sectors.get(sector, 0) + 1
        
        # Calculate Herfindahl-Hirschman Index
        total_positions = len(self.current_holdings)
        hhi = sum((count / total_positions) ** 2 for count in sectors.values())
        
        # Convert to diversification score (100 - HHI * 100)
        diversification_score = max(0, 100 - (hhi * 100))
        
        return round(diversification_score, 1)
    
    def run_stress_test(self) -> Dict:
        """Run simple stress test scenarios"""
        stress_scenarios = {
            'market_crash': -0.15,  # 15% market crash
            'market_bull_run': 0.25,  # 25% bull run
            'sector_rotation': -0.10,  # Sector rotation risk
            'liquidity_crisis': 0.20,  # Liquidity crunch
        }
        
        results = {}
        total_value = sum(
            qty * price_data['price']
            for ticker, (qty, _) in self.current_holdings.items()
            if ticker in self.daily_prices
        )
        
        for scenario, impact in stress_scenarios.items():
            scenario_impact = total_value * impact
            results[scenario] = {
                'impact_percent': impact * 100,
                'impact_amount': scenario_impact,
                'new_portfolio_value': total_value + scenario_impact
            }
        
        return results
    
    def generate_buy_signals(self, predictions: Dict) -> List[Dict]:
        """Generate buy signals based on predictions and profit projections"""
        buy_signals = []
        
        for ticker, prediction in predictions.items():
            if ticker in self.current_holdings:
                continue
                
            confidence = prediction.get('adjusted_confidence', prediction.get('confidence', 0))
            risk_score = prediction.get('risk_score', 10)
            
            if confidence > 0.7 and risk_score <= 5:
                projected_gain = self.estimate_daily_gain(ticker, prediction)
                
                buy_signals.append({
                    'ticker': ticker,
                    'quantity': self.calculate_position_size(confidence, risk_score),
                    'entry_price': prediction.get('current_price', 0),
                    'confidence': confidence,
                    'risk_score': risk_score,
                    'projected_daily_gain': projected_gain,
                    'reason': 'Strong prediction with low risk'
                })
        
        return sorted(buy_signals, key=lambda x: x['projected_daily_gain'], reverse=True)
    
    def calculate_position_size(self, confidence: float, risk_score: float) -> int:
        """Calculate optimal position size based on confidence and risk"""
        base_position = 10
        confidence_multiplier = 0.5 + (confidence * 1.5)
        risk_penalty = max(0.1, 1 - (risk_score / 20))
        
        position_size = int(base_position * confidence_multiplier * risk_penalty)
        return max(5, min(position_size, 50))
    
    def estimate_daily_gain(self, ticker: str, prediction: Dict) -> float:
        """Estimate potential daily gain for a position"""
        current_price = prediction.get('current_price', 0)
        confidence = prediction.get('adjusted_confidence', prediction.get('confidence', 0))
        
        if current_price <= 0:
            return 0
        
        # Use historical volatility for projection
        volatility = self.estimate_stock_volatility(ticker)
        estimated_gain_pct = confidence * 0.03
        estimated_gain_pct *= max(0.5, 1 - volatility)
        
        return current_price * estimated_gain_pct
    
    def get_empty_metrics(self) -> Dict:
        """Return empty metrics structure"""
        return {
            'total_portfolio_value': 0,
            'cost_basis': 0,
            'total_unrealized_pnl': 0,
            'total_pnl_percentage': 0,
            'day_change_pct': 0,
            'positions_count': 0,
            'top_performers': [],
            'bottom_performers': [],
            'risk_metrics': self.get_default_risk_metrics(),
            'projection_horizon': '1_day',
            'last_updated': datetime.now().isoformat()
        }
    
    def get_default_risk_metrics(self) -> Dict:
        """Return default risk metrics"""
        return {
            'portfolio_volatility': 0,
            'risk_score': 5,
            'risk_category': 'Medium Risk',
            'risk_description': 'Insufficient data for risk analysis',
            'value_at_risk': 0,
            'diversification_score': 0,
            'stress_test_results': {}
        }
    
    def get_ticker_sector(self, ticker: str) -> str:
        """Get sector for a ticker (simplified)"""
        sectors = {
            'AAPL': 'Technology', 'MSFT': 'Technology', 'GOOGL': 'Technology', 'AMZN': 'Consumer',
            'TSLA': 'Automotive', 'NVDA': 'Technology', 'META': 'Social Media',
            'JPM': 'Finance', 'V': 'Finance', 'BAC': 'Finance', 'WFC': 'Finance',
            'JNJ': 'Healthcare', 'PFE': 'Healthcare', 'UNH': 'Healthcare', 'CVS': 'Healthcare',
            'WMT': 'Retail', 'DIS': 'Entertainment', 'KO': 'Consumer', 'PEP': 'Consumer',
            'XOM': 'Energy', 'CVX': 'Energy', 'AAPL': 'Technology'
        }
        return sectors.get(ticker, 'Other')
