import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union
import yfinance as yf
import asyncio
from dataclasses import dataclass

from core.profit_projection import TRAIN_TICKERS
from utils.data_loader import get_prepared_data, preprocess_data, extract_scale_invariant_features
from utils.indicators import add_all_indicators
from utils.portfolio import calculate_risk_score

@dataclass
class Trade:
    """Trade execution record"""
    ticker: str
    quantity: int
    price: float
    stop_loss: float
    take_profit: float
    entry_time: str
    exit_time: str = None
    exit_reason: str = None
    pnl: float = None
    confidence: float = None

class InventoryManager:
    """
    Advanced inventory management system for 50+ stock universe.
    
    Manages portfolio construction, position sizing, risk controls,
    and automated trading decisions based on prediction quality and
    portfolio optimization.
    """
    
    def __init__(self, max_portfolio_size: int = 25, max_sector_exposure: float = 0.4):
        self.holdings = {}  # ticker -> position data
        self.max_portfolio_size = max_portfolio_size
        self.max_sector_exposure = max_sector_exposure
        self.transaction_log = []
        self.risk_limits = {
            'max_position_size': 0.15,  # 15% of portfolio
            'max_sector_risk': 0.3,     # 30% sector exposure
            'min_quality_score': 7.0,   # Minimum quality threshold
            'max_portfolio_volatility': 0.4  # 40% max portfolio volatility
        }
        self.active_positions = {}  # position_id -> Trade
        
    def process_prediction_signals(self, predictions: Dict) -> List[Trade]:
        """
        Process enhanced prediction signals and update inventory.
        
        Args:
            predictions: Dictionary of ticker -> prediction data
            
        Returns:
            List of executed trades
        """
        print("Processing prediction signals for inventory management...")
        
        # Get current sector exposure
        current_sector_exposure = self.calculate_sector_exposure()
        
        # Generate buy candidates from predictions
        buy_candidates = self.generate_buy_candidates(predictions)
        
        # Prioritize and filter candidates
        buy_candidates = self.prioritize_buys(buy_candidates, current_sector_exposure)
        
        # Execute trades
        executed_trades = self.execute_trades(buy_candidates)
        
        return executed_trades
    
    def generate_buy_candidates(self, predictions: Dict) -> List[Dict]:
        """Generate potential buy candidates from predictions"""
        candidates = []
        
        for ticker, prediction in predictions.items():
            # Skip if already held
            if ticker in self.holdings:
                continue
                
            # Apply quality filters
            if not self.passes_quality_filters(ticker, prediction):
                continue
            
            # Calculate quality score
            quality_score = self.calculate_quality_score(prediction)
            
            # Calculate suitability for current portfolio
            current_sector_exposure = self.calculate_sector_exposure()
            suitability = self.calculate_suitability(prediction, ticker, current_sector_exposure)
            
            candidates.append({
                'ticker': ticker,
                'prediction': prediction,
                'quality_score': quality_score,
                'suitability': suitability,
                'sector': self.get_ticker_sector(ticker)
            })
        
        return candidates
    
    def calculate_quality_score(self, prediction: Dict) -> float:
        """
        Calculate comprehensive quality score for a prediction.
        
        Score ranges from 0-100, with higher scores indicating better predictions.
        """
        weights = {
            'confidence': 0.35,
            'risk': 0.20,
            'momentum': 0.20,
            'sector_diversity': 0.10,
            'volatility': 0.10,
            'technical': 0.05
        }
        
        score = 0
        
        # Confidence component (0-35 points)
        confidence = prediction.get('adjusted_confidence', prediction.get('confidence', 0))
        confidence_score = min(35, confidence * 100)
        score += confidence_score
        
        # Risk component (0-20 points, inverted - lower risk = higher score)
        risk_score = prediction.get('risk_score', 10)
        risk_score_normalized = min(10, max(1, risk_score))
        risk_score_component = (10 - risk_score_normalized) * 2  # 0-20 points
        score += risk_score_component
        
        # Momentum component (0-20 points)
        momentum = prediction.get('momentum', 0.5)
        momentum_score = momentum * 20
        score += momentum_score
        
        # Sector diversity component (0-10 points)
        sector = prediction.get('sector', 'Unknown')
        sector_score = self.get_sector_quality_score(sector)
        score += sector_score
        
        # Volatility component (0-10 points)
        volatility = prediction.get('volatility', 0.35)
        vol_score = max(0, 10 - (volatility * 10))  # Lower volatility = higher score
        score += vol_score
        
        # Technical analysis component (0-5 points)
        tech_score = prediction.get('technical_score', 0) * 5
        score += tech_score
        
        return min(100, score)
    
    def calculate_suitability(self, prediction: Dict, ticker: str, 
                             current_sector_exposure: Dict) -> float:
        """Calculate how well a prediction fits current portfolio"""
        suitability_factors = []
        
        # Sector diversification bonus
        sector = self.get_ticker_sector(ticker)
        sector_count = len(current_sector_exposure)
        sector_diversity_bonus = min(0.2, sector_count * 0.05)
        suitability_factors.append(('sector_diversity', sector_diversity_bonus))
        
        # Risk-adjusted return
        confidence = prediction.get('adjusted_confidence', prediction.get('confidence', 0))
        risk_score = prediction.get('risk_score', 10)
        risk_adjusted_return = (confidence * 100 - risk_score) / 100
        suitability_factors.append(('risk_adjusted_return', risk_adjusted_return))
        
        # Sector-specific factors
        sector_suitability = self.get_sector_suitability(sector, current_sector_exposure)
        suitability_factors.append(('sector_suitability', sector_suitability))
        
        # Current position limits
        if len(self.holdings) >= self.max_portfolio_size:
            suitability_factors.append(('portfolio_size', -1.0))  # Penalize if at max size
        
        # Calculate overall suitability score
        total_suitability = sum(factor * weight for factor, weight in suitability_factors)
        
        return min(1.0, max(0.0, total_suitability))
    
    def prioritize_buys(self, candidates: List[Dict], 
                       current_sector_exposure: Dict) -> List[Dict]:
        """Prioritize buy candidates based on quality and suitability"""
        # Apply quality threshold
        candidates = [c for c in candidates if c['quality_score'] >= self.risk_limits['min_quality_score']]
        
        # Sort by priority: quality score * suitability
        candidates.sort(key=lambda x: (x['quality_score'] * x['suitability']), reverse=True)
        
        return candidates
    
    def has_capacity_for_candidate(self, candidate: Dict) -> bool:
        """Check if we have capacity for a new position"""
        # Portfolio size check
        if len(self.holdings) >= self.max_portfolio_size:
            return False
        
        # Sector exposure check
        current_sector_exposure = self.calculate_sector_exposure()
        sector = candidate['sector']
        
        if sector in current_sector_exposure:
            current_exposure = current_sector_exposure[sector]
            additional_exposure = candidate['suitability'] * 0.1
            
            if current_exposure + additional_exposure > self.max_sector_exposure:
                return False
        
        # Quality threshold
        if candidate['quality_score'] < self.risk_limits['min_quality_score']:
            return False
        
        return True
    
    def passes_risk_checks(self, candidate: Dict) -> bool:
        """Apply additional risk management checks"""
        ticker = candidate['ticker']
        confidence = candidate['confidence']
        risk_score = candidate['risk_score']
        
        # Basic confidence and risk thresholds
        if confidence < 0.6:
            return False
            
        if risk_score > 8:
            return False
        
        # Sector concentration check
        if self.has_position_in_sector(ticker):
            sector_exposure = self.calculate_sector_exposure()
            sector = candidate['sector']
            
            if sector_exposure.get(sector, 0) > 0.25:
                return False
        
        return True
    
    def execute_trades(self, candidates: List[Dict]) -> List[Trade]:
        """Execute trades based on prioritized candidates"""
        executed_trades = []
        
        for candidate in candidates:
            if not self.has_capacity_for_candidate(candidate):
                continue
                
            if not self.passes_risk_checks(candidate):
                continue
            
            trade = self.create_trade(candidate)
            if trade:
                self.add_to_inventory(trade)
                self.active_positions[trade.position_id] = trade
                executed_trades.append(trade)
                
                print(f"EXECUTED: {trade.ticker} - {trade.quantity} shares at ${trade.price:.2f}")
        
        return executed_trades
    
    def create_trade(self, candidate: Dict) -> Optional[Trade]:
        """Create a trade execution plan"""
        ticker = candidate['ticker']
        prediction = candidate['prediction']
        
        # Calculate optimal position size
        position_size = self.calculate_optimal_position_size(candidate)
        
        # Get current price
        current_price = prediction.get('current_price', 0)
        if current_price <= 0:
            return None
        
        # Calculate stop-loss and take-profit with adjustments
        stop_loss = self.calculate_stop_loss(current_price, prediction)
        take_profit = self.calculate_take_profit(current_price, prediction)
        
        # Create position ID
        position_id = f"{ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return Trade(
            ticker=ticker,
            quantity=position_size,
            price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_time=datetime.now().isoformat(),
            confidence=prediction.get('adjusted_confidence', prediction.get('confidence'))
        )
    
    def calculate_optimal_position_size(self, candidate: Dict) -> int:
        """Calculate optimal position size based on multiple factors"""
        base_position = 100  # Base position in dollars
        
        # Quality multiplier
        quality_multiplier = candidate['quality_score'] / 100
        
        # Risk multiplier (inverse relationship)
        risk_multiplier = max(0.3, 1 - (candidate['risk_score'] / 20))
        
        # Suitability multiplier
        suitability_multiplier = candidate['suitability']
        
        # Calculate final position size
        position_size = int(base_position * quality_multiplier * risk_multiplier * suitability_multiplier)
        
        return max(100, min(position_size, 5000))  # $100 to $5000 range
    
    def calculate_stop_loss(self, entry_price: float, prediction: Dict) -> float:
        """Calculate stop-loss price based on volatility and prediction quality"""
        base_stop_loss_pct = 0.02  # 2% base stop loss
        
        # Adjust based on prediction confidence
        confidence = prediction.get('adjusted_confidence', prediction.get('confidence', 0.5))
        confidence_adjustment = (confidence - 0.5) * 0.01  # +/- 1% adjustment
        
        # Adjust based on risk score
        risk_score = prediction.get('risk_score', 5)
        risk_adjustment = max(-0.01, (risk_score - 5) * 0.002)  # +/- 1% adjustment
        
        # Adjust based on volatility
        volatility = prediction.get('volatility', 0.35)
        volatility_adjustment = volatility * 0.01  # Higher volatility = wider stop
        
        # Calculate final stop-loss percentage
        stop_loss_pct = base_stop_loss_pct + confidence_adjustment + risk_adjustment + volatility_adjustment
        
        # Ensure reasonable bounds
        stop_loss_pct = max(0.01, min(0.05, stop_loss_pct))  # 1% to 5%
        
        return entry_price * (1 - stop_loss_pct)
    
    def calculate_take_profit(self, entry_price: float, prediction: Dict) -> float:
        """Calculate take-profit price based on prediction and momentum"""
        base_take_profit_pct = 0.05  # 5% base take profit
        
        # Adjust based on prediction strength
        confidence = prediction.get('adjusted_confidence', prediction.get('confidence', 0.5))
        confidence_adjustment = (confidence - 0.5) * 0.03  # +/- 3% adjustment
        
        # Adjust based on momentum
        momentum = prediction.get('momentum', 0.5)
        momentum_adjustment = (momentum - 0.5) * 0.02  # +/- 2% adjustment
        
        # Adjust based on risk/reward ratio
        risk_score = prediction.get('risk_score', 5)
        reward_adjustment = min(0.03, (10 - risk_score) * 0.003)  # Lower risk = higher reward
        
        # Calculate final take-profit percentage
        take_profit_pct = base_take_profit_pct + confidence_adjustment + momentum_adjustment + reward_adjustment
        
        # Ensure reasonable bounds
        take_profit_pct = max(0.03, min(0.15, take_profit_pct))  # 3% to 15%
        
        return entry_price * (1 + take_profit_pct)
    
    def add_to_inventory(self, trade: Trade):
        """Add a trade to the holdings"""
        self.holdings[trade.ticker] = {
            'quantity': trade.quantity,
            'avg_price': trade.price,
            'current_price': trade.price,  # Will be updated later
            'sector': self.get_ticker_sector(trade.ticker),
            'risk_score': self.get_ticker_risk(trade.ticker),
            'entry_date': trade.entry_time,
            'stop_loss': trade.stop_loss,
            'take_profit': trade.take_profit,
            'trailing_stop': trade.stop_loss * 0.98  # 2% trailing stop
        }
    
    def calculate_sector_exposure(self) -> Dict:
        """Calculate current sector exposure"""
        sector_exposure = {}
        
        for ticker, position in self.holdings.items():
            sector = position['sector']
            current_value = position['quantity'] * position['current_price']
            
            if sector not in sector_exposure:
                sector_exposure[sector] = 0
            
            sector_exposure[sector] += current_value
        
        return sector_exposure
    
    def has_position_in_sector(self, ticker: str) -> bool:
        """Check if we already have a position in the same sector"""
        sector = self.get_ticker_sector(ticker)
        return any(position['sector'] == sector for position in self.holdings.values())
    
    def get_ticker_sector(self, ticker: str) -> str:
        """Get sector for a ticker"""
        sectors = {
            'AAPL': 'Technology', 'MSFT': 'Technology', 'GOOGL': 'Technology', 'AMZN': 'Consumer',
            'TSLA': 'Automotive', 'NVDA': 'Technology', 'META': 'Social Media',
            'JPM': 'Finance', 'V': 'Finance', 'BAC': 'Finance', 'WFC': 'Finance',
            'JNJ': 'Healthcare', 'PFE': 'Healthcare', 'UNH': 'Healthcare', 'CVS': 'Healthcare',
            'WMT': 'Retail', 'DIS': 'Entertainment', 'KO': 'Consumer', 'PEP': 'Consumer',
            'XOM': 'Energy', 'CVX': 'Energy', 'AMD': 'Technology', 'INTC': 'Technology',
            'CRM': 'Technology', 'NFLX': 'Entertainment', 'IBM': 'Technology'
        }
        return sectors.get(ticker, 'Other')
    
    def get_ticker_risk(self, ticker: str) -> float:
        """Get risk score for a ticker"""
        # Simple risk scoring based on ticker characteristics
        high_risk_tickers = ['TSLA', 'NVDA', 'AMD']
        medium_risk_tickers = ['AAPL', 'MSFT', 'AMZN']
        
        if ticker in high_risk_tickers:
            return 8.0
        elif ticker in medium_risk_tickers:
            return 5.0
        else:
            return 6.0
    
    def get_sector_quality_score(self, sector: str) -> float:
        """Get quality score for a sector"""
        sector_scores = {
            'Technology': 85,
            'Finance': 75,
            'Healthcare': 80,
            'Consumer': 70,
            'Energy': 60,
            'Automotive': 65,
            'Entertainment': 70,
            'Other': 50
        }
        return sector_scores.get(sector, 50)
    
    def get_sector_suitability(self, sector: str, current_exposure: Dict) -> float:
        """Calculate suitability of a sector for current portfolio"""
        if sector not in current_exposure:
            return 1.0  # Good - sector not yet invested
        
        # Check if already over-exposed
        sector_exposure = current_exposure[sector]
        if sector_exposure > 0.25:  # 25% threshold
            return 0.5  # Poor - over-exposed
        
        return 1.0  # Good - within limits
    
    def process_exit_signals(self):
        """Process exit signals for active positions"""
        for position_id, position in list(self.active_positions.items()):
            if position.exit_time:
                continue
                
            # Check stop-loss
            if position.stop_loss and position.current_price:
                if position.current_price <= position.stop_loss:
                    self.close_position(position_id, 'Stop-loss triggered')
            
            # Check take-profit
            if position.take_profit and position.current_price:
                if position.current_price >= position.take_profit:
                    self.close_position(position_id, 'Take-profit triggered')
    
    def close_position(self, position_id: str, reason: str):
        """Close a position"""
        if position_id in self.active_positions:
            position = self.active_positions[position_id]
            position.exit_time = datetime.now().isoformat()
            position.exit_reason = reason
            position.status = 'CLOSED'
            
            # Update holdings
            if position.ticker in self.holdings:
                self.holdings[position.ticker]['current_price'] = position.exit_price
            
            print(f"CLOSED: {position.ticker} at ${position.exit_price:.2f} - {reason}")
    
    def update_position_prices(self, current_prices: Dict):
        """Update current prices for active positions"""
        for position_id, position in self.active_positions.items():
            if position.ticker in current_prices:
                position.current_price = current_prices[position.ticker]
                position.unrealized_pnl = (position.current_price - position.price) * position.quantity
                
                # Update stop-loss with trailing
                if position.trailing_stop:
                    position.stop_loss = max(position.stop_loss, position.current_price * 0.98)
    
    def calculate_portfolio_metrics(self) -> Dict:
        """Calculate comprehensive portfolio metrics"""
        if not self.holdings:
            return self.get_empty_portfolio_metrics()
        
        total_value = sum(
            position['quantity'] * position['current_price']
            for position in self.holdings.values()
        )
        
        cost_basis = sum(
            position['quantity'] * position['avg_price']
            for position in self.holdings.values()
        )
        
        total_pnl = total_value - cost_basis
        total_pnl_percentage = (total_pnl / cost_basis * 100) if cost_basis > 0 else 0
        
        return {
            'total_portfolio_value': total_value,
            'cost_basis': cost_basis,
            'total_unrealized_pnl': total_pnl,
            'total_pnl_percentage': total_pnl_percentage,
            'positions_count': len(self.holdings),
            'sector_breakdown': self.calculate_sector_breakdown(),
            'risk_metrics': self.calculate_portfolio_risk_metrics(),
            'last_updated': datetime.now().isoformat()
        }
    
    def calculate_sector_breakdown(self) -> Dict:
        """Calculate sector allocation breakdown"""
        sector_allocation = {}
        total_value = sum(
            position['quantity'] * position['current_price']
            for position in self.holdings.values()
        )
        
        if total_value == 0:
            return {}
        
        for ticker, position in self.holdings.items():
            sector = position['sector']
            sector_value = position['quantity'] * position['current_price']
            sector_allocation[sector] = sector_allocation.get(sector, 0) + sector_value
        
        # Convert to percentages
        for sector in sector_allocation:
            sector_allocation[sector] = (sector_allocation[sector] / total_value) * 100
        
        return sector_allocation
    
    def calculate_portfolio_risk_metrics(self) -> Dict:
        """Calculate comprehensive risk metrics"""
        if not self.holdings:
            return self.get_default_risk_metrics()
        
        total_value = sum(
            position['quantity'] * position['current_price']
            for position in self.holdings.values()
        )
        
        if total_value == 0:
            return self.get_default_risk_metrics()
        
        # Calculate portfolio volatility
        portfolio_volatility = 0
        weight_sum = 0
        
        for ticker, position in self.holdings.items():
            stock_value = position['quantity'] * position['current_price']
            stock_volatility = self.get_ticker_risk(ticker) / 10  # Convert to 0-1 scale
            
            portfolio_volatility += (stock_value / total_value) * stock_volatility
            weight_sum += stock_value / total_value
        
        # Risk score (1-10 scale)
        risk_score = min(10, max(1, portfolio_volatility * 25))
        
        # Risk category
        if risk_score <= 3:
            risk_category = 'Low Risk'
        elif risk_score <= 6:
            risk_category = 'Medium Risk'
        else:
            risk_category = 'High Risk'
        
        return {
            'portfolio_volatility': portfolio_volatility,
            'risk_score': round(risk_score, 1),
            'risk_category': risk_category,
            'diversification_score': self.calculate_diversification_score(),
            'max_single_position': self.calculate_max_single_position(),
            'sector_concentration_risk': self.calculate_sector_concentration_risk()
        }
    
    def calculate_diversification_score(self) -> float:
        """Calculate portfolio diversification score"""
        if not self.holdings:
            return 0.0
        
        # Herfindahl-Hirschman Index for sector concentration
        sector_counts = {}
        total_positions = len(self.holdings)
        
        for position in self.holdings.values():
            sector = position['sector']
            sector_counts[sector] = sector_counts.get(sector, 0) + 1
        
        # Calculate HHI
        hhi = sum((count / total_positions) ** 2 for count in sector_counts.values())
        
        # Convert to diversification score (100 - HHI * 100)
        diversification_score = max(0, 100 - (hhi * 100))
        
        return round(diversification_score, 1)
    
    def calculate_max_single_position(self) -> float:
        """Calculate maximum single position percentage"""
        if not self.holdings:
            return 0.0
        
        total_value = sum(
            position['quantity'] * position['current_price']
            for position in self.holdings.values()
        )
        
        max_position = max(
            (position['quantity'] * position['current_price']) / total_value
            for position in self.holdings.values()
        )
        
        return round(max_position * 100, 1)
    
    def calculate_sector_concentration_risk(self) -> Dict:
        """Calculate sector concentration risk"""
        sector_exposure = self.calculate_sector_breakdown()
        
        high_concentration_sectors = []
        for sector, exposure in sector_exposure.items():
            if exposure > 30:  # 30% threshold
                high_concentration_sectors.append({
                    'sector': sector,
                    'exposure': exposure,
                    'risk_level': 'High'
                })
            elif exposure > 20:  # 20% threshold
                high_concentration_sectors.append({
                    'sector': sector,
                    'exposure': exposure,
                    'risk_level': 'Medium'
                })
        
        return {
            'high_concentration_sectors': high_concentration_sectors,
            'total_sectors': len(sector_exposure),
            'diversification_ratio': len(sector_exposure) / len(self.get_sector_list())
        }
    
    def get_sector_list(self) -> List[str]:
        """Get list of all possible sectors"""
        return [
            'Technology', 'Finance', 'Healthcare', 'Consumer', 
            'Energy', 'Automotive', 'Entertainment', 'Other'
        ]
    
    def get_empty_portfolio_metrics(self) -> Dict:
        """Return empty portfolio metrics"""
        return {
            'total_portfolio_value': 0,
            'cost_basis': 0,
            'total_unrealized_pnl': 0,
            'total_pnl_percentage': 0,
            'positions_count': 0,
            'sector_breakdown': {},
            'risk_metrics': self.get_default_risk_metrics(),
            'last_updated': datetime.now().isoformat()
        }
    
    def get_default_risk_metrics(self) -> Dict:
        """Return default risk metrics"""
        return {
            'portfolio_volatility': 0,
            'risk_score': 5,
            'risk_category': 'Medium Risk',
            'diversification_score': 0,
            'max_single_position': 0,
            'sector_concentration_risk': {
                'high_concentration_sectors': [],
                'total_sectors': 0,
                'diversification_ratio': 0
            }
        }
