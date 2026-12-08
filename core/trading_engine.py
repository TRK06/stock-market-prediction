import asyncio
import time
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass
import yfinance as yf

from core.profit_projection import TRAIN_TICKERS
from core.inventory_manager import InventoryManager

@dataclass
class TradingSignal:
    """Trading signal data structure"""
    ticker: str
    signal_type: str  # 'BUY', 'SELL', 'HOLD'
    confidence: float
    risk_score: float
    timestamp: str
    momentum: float = 0.0
    enhanced_signal: str = None
    adjusted_confidence: float = None

@dataclass
class Position:
    """Active trading position"""
    ticker: str
    quantity: int
    entry_price: float
    entry_time: str
    stop_loss_price: float
    take_profit_price: float
    current_price: float = None
    unrealized_pnl: float = None
    status: str = 'ACTIVE'

class RealTimeTradingEngine:
    """
    Real-time trading engine for automated signal processing and execution.
    
    Continuously monitors market data, processes trading signals, and executes
    trades based on predefined strategies and risk management rules.
    """
    
    def __init__(self, update_interval: int = 60):
        self.update_interval = update_interval  # seconds
        self.last_update = None
        self.prediction_cache = {}
        self.momentum_data = {}
        self.active_positions = {}
        self.inventory_manager = InventoryManager()
        self.signals_queue = []
        self.execution_stats = {
            'total_signals': 0,
            'executed_buys': 0,
            'executed_sells': 0,
            'total_pnl': 0.0,
            'success_rate': 0.0
        }
        
    async def start_monitoring(self):
        """Start continuous real-time monitoring"""
        print(f"Starting real-time trading engine with {self.update_interval}s interval")
        print("Monitoring 50 stocks for trading opportunities...")
        
        while True:
            try:
                await self.update_all_data()
                await self.process_signals()
                await self.execute_strategies()
                await self.update_positions()
                
                await asyncio.sleep(self.update_interval)
                
            except Exception as e:
                print(f"Monitoring error: {e}")
                await asyncio.sleep(30)
    
    async def update_all_data(self):
        """Update all market data and indicators"""
        print(f"Updating market data - {datetime.now().strftime('%H:%M:%S')}")
        
        tasks = [
            self.update_predictions(),
            self.update_momentum(),
            self.update_prices()
        ]
        
        await asyncio.gather(*tasks, return_exceptions=True)
        
        # Update last update time
        self.last_update = datetime.now()
    
    async def update_predictions(self):
        """Update predictions for all tickers"""
        print("  Fetching predictions for 50 stocks...")
        
        predictions = {}
        
        # Process in batches to avoid overwhelming APIs
        batch_size = 10
        ticker_batches = [TRAIN_TICKERS[i:i+batch_size] for i in range(0, len(TRAIN_TICKERS), batch_size)]
        
        for batch_idx, ticker_batch in enumerate(ticker_batches):
            print(f"    Processing batch {batch_idx + 1}/{len(ticker_batches)}")
            
            batch_predictions = {}
            for ticker in ticker_batch:
                try:
                    pred = await self.get_prediction(ticker)
                    if pred:
                        batch_predictions[ticker] = pred
                except Exception as e:
                    print(f"    Error getting prediction for {ticker}: {e}")
                    continue
            
            predictions.update(batch_predictions)
        
        self.prediction_cache = predictions
        print(f"  Loaded {len(predictions)} predictions")
    
    async def get_prediction(self, ticker: str) -> Optional[Dict]:
        """Get enhanced prediction for a single ticker"""
        try:
            # Use the existing predict.py functionality
            from predict import predict_ticker
            
            pred_result, _ = predict_ticker(ticker)
            
            # Enhance with additional signals
            enhanced_pred = self.enhance_prediction(pred_result, ticker)
            
            return enhanced_pred
            
        except Exception as e:
            print(f"    Failed to get prediction for {ticker}: {e}")
            return None
    
    def enhance_prediction(self, base_prediction: Dict, ticker: str) -> Dict:
        """Enhance base prediction with additional signals"""
        enhanced = base_prediction.copy()
        
        # Add momentum signal
        momentum = self.calculate_momentum(ticker)
        enhanced['momentum'] = momentum
        
        # Adjust recommendation based on momentum and other factors
        confidence = enhanced.get('confidence', 0)
        risk_score = enhanced.get('risk_score', 10)
        
        # Enhanced signal logic
        if momentum > 0.8 and enhanced['recommendation'] == 'BUY':
            enhanced['enhanced_signal'] = 'STRONG_BUY'
            enhanced['adjusted_confidence'] = min(0.99, confidence * 1.2)
            enhanced['signal_strength'] = 'very_strong'
            
        elif momentum < 0.3 and enhanced['recommendation'] == 'BUY':
            enhanced['enhanced_signal'] = 'BUY_CAUTION'
            enhanced['adjusted_confidence'] = max(0.5, confidence * 0.8)
            enhanced['signal_strength'] = 'weak'
            
        elif enhanced['recommendation'] == 'SELL' and momentum > 0.7:
            enhanced['enhanced_signal'] = 'SELL_CAUTION'
            enhanced['adjusted_confidence'] = confidence * 0.9
            enhanced['signal_strength'] = 'moderate'
        
        # If no enhancement, use original recommendation
        if 'enhanced_signal' not in enhanced:
            enhanced['enhanced_signal'] = enhanced['recommendation']
            enhanced['adjusted_confidence'] = confidence
            enhanced['signal_strength'] = 'moderate'
        
        # Add technical analysis score
        enhanced['technical_score'] = self.calculate_technical_score(ticker)
        
        # Add volatility estimate
        enhanced['volatility'] = self.estimate_volatility(ticker)
        
        return enhanced
    
    def calculate_momentum(self, ticker: str) -> float:
        """Calculate momentum indicator for a ticker"""
        try:
            ticker_data = yf.download(ticker, period='20d', progress=False)
            if ticker_data.empty:
                return 0.5
            
            # Calculate various momentum indicators
            returns = ticker_data['Close'].pct_change().dropna()
            
            # RSI momentum
            rsi = self.calculate_rsi(ticker_data['Close'])
            rsi_momentum = (rsi - 50) / 50
            
            # Price momentum (20-day rolling average of daily returns)
            price_momentum = returns.rolling(window=10).mean().iloc[-1] if len(returns) >= 10 else 0
            
            # Volume momentum
            volume_momentum = ticker_data['Volume'].pct_change().rolling(window=5).mean().iloc[-1] if len(ticker_data['Volume']) >= 5 else 0
            
            # Combine indicators
            momentum = (rsi_momentum * 0.4 + price_momentum * 0.4 + volume_momentum * 0.2)
            
            # Normalize to 0-1 range
            momentum = (momentum + 2) / 4  # Assume range around -2 to +2
            
            return max(0, min(1, momentum))
            
        except Exception as e:
            print(f"    Error calculating momentum for {ticker}: {e}")
            return 0.5
    
    def calculate_rsi(self, prices, period=14):
        """Calculate RSI indicator"""
        deltas = prices.diff()
        gains = deltas.clip(lower=0)
        losses = -deltas.clip(upper=0)
        
        avg_gain = gains.rolling(window=period).mean()
        avg_loss = losses.rolling(window=period).mean()
        
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi.iloc[-1] if not rsi.empty else 50
    
    def calculate_technical_score(self, ticker: str) -> float:
        """Calculate technical analysis score"""
        try:
            ticker_data = yf.download(ticker, period='30d', progress=False)
            if ticker_data.empty:
                return 0.5
            
            # Calculate various technical indicators
            prices = ticker_data['Close']
            volumes = ticker_data['Volume']
            
            # Moving average alignment
            ma20 = prices.rolling(window=20).mean().iloc[-1]
            ma50 = prices.rolling(window=50).mean().iloc[-1] if len(prices) >= 50 else ma20
            
            # Current price vs moving averages
            price_vs_ma20 = (prices.iloc[-1] - ma20) / ma20
            price_vs_ma50 = (prices.iloc[-1] - ma50) / ma50 if ma50 > 0 else 0
            
            # Volume analysis
            avg_volume = volumes.rolling(window=20).mean().iloc[-1]
            current_volume = volumes.iloc[-1]
            volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
            
            # RSI (simplified)
            rsi = self.calculate_rsi(prices)
            
            # Calculate technical score
            ma_alignment = min(1.0, max(0.0, (price_vs_ma20 + 0.5) / 1.5))  # Normalized
            rsi_score = rsi / 100  # Normalize to 0-1
            volume_score = min(1.0, volume_ratio / 3)  # Cap at 3x average
            
            technical_score = (ma_alignment * 0.4 + rsi_score * 0.4 + volume_score * 0.2)
            
            return technical_score
            
        except Exception as e:
            print(f"    Error calculating technical score for {ticker}: {e}")
            return 0.5
    
    def estimate_volatility(self, ticker: str) -> float:
        """Estimate stock volatility"""
        try:
            ticker_data = yf.download(ticker, period='30d', progress=False)
            if ticker_data.empty or 'Close' not in ticker_data.columns:
                return 0.35
            
            returns = ticker_data['Close'].pct_change().dropna()
            if len(returns) > 10:
                volatility = returns.std() * np.sqrt(252)  # Annualized
                return min(0.5, max(0.15, volatility))  # Bound between 15% and 50%
            
            return 0.35
        except:
            return 0.35
    
    async def update_momentum(self):
        """Update momentum data for all tickers"""
        print("  Updating momentum indicators...")
        
        tasks = [self.calculate_momentum(ticker) for ticker in TRAIN_TICKERS]
        momentum_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for ticker, momentum in zip(TRAIN_TICKERS, momentum_results):
            if not isinstance(momentum, Exception):
                self.momentum_data[ticker] = momentum
    
    async def update_prices(self):
        """Update current prices for all tickers"""
        print("  Updating current prices...")
        
        current_prices = {}
        for ticker in TRAIN_TICKERS:
            try:
                ticker_data = yf.download(ticker, period='1d', progress=False)
                if not ticker_data.empty:
                    current_prices[ticker] = ticker_data['Close'].iloc[-1]
            except Exception as e:
                print(f"    Error updating price for {ticker}: {e}")
        
        # Update active positions with current prices
        for position in self.active_positions.values():
            if position.ticker in current_prices:
                position.current_price = current_prices[position.ticker]
                position.unrealized_pnl = (
                    (position.current_price - position.entry_price) * position.quantity
                )
    
    def process_signals(self):
        """Process and prioritize trading signals"""
        trading_signals = []
        
        for ticker, prediction in self.prediction_cache.items():
            if 'enhanced_signal' not in prediction:
                continue
            
            signal = prediction['enhanced_signal']
            confidence = prediction.get('adjusted_confidence', prediction['confidence'])
            
            if signal in ['STRONG_BUY', 'BUY']:
                trading_signals.append({
                    'ticker': ticker,
                    'signal': signal,
                    'confidence': confidence,
                    'risk_score': prediction.get('risk_score', 10),
                    'momentum': prediction.get('momentum', 0),
                    'technical_score': prediction.get('technical_score', 0.5),
                    'timestamp': datetime.now().isoformat()
                })
            
            elif signal in ['SELL', 'SELL_CAUTION']:
                trading_signals.append({
                    'ticker': ticker,
                    'signal': signal,
                    'confidence': confidence,
                    'risk_score': prediction.get('risk_score', 10),
                    'momentum': prediction.get('momentum', 0),
                    'timestamp': datetime.now().isoformat()
                })
        
        # Filter and prioritize signals
        buy_signals = [s for s in trading_signals if s['signal'] in ['STRONG_BUY', 'BUY']]
        sell_signals = [s for s in trading_signals if s['signal'] in ['SELL', 'SELL_CAUTION']]
        
        # Sort by priority
        buy_signals.sort(key=lambda x: (
            x['confidence'] * x['technical_score'] * (1 + x['momentum'])
        ), reverse=True)
        
        sell_signals.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Add to execution queue
        self.signals_queue.extend(buy_signals)
        self.signals_queue.extend(sell_signals)
        
        self.execution_stats['total_signals'] += len(trading_signals)
        
        print(f"  Processed {len(trading_signals)} signals ({len(buy_signals)} buy, {len(sell_signals)} sell)")
    
    async def execute_strategies(self):
        """Execute trades based on trading signals"""
        if not self.signals_queue:
            return
        
        # Process buy signals
        buy_signals = [s for s in self.signals_queue if s['signal'] in ['STRONG_BUY', 'BUY']]
        
        for signal in buy_signals[:5]:  # Limit to top 5 buys
            await self.execute_buy_signal(signal)
        
        # Process sell signals
        sell_signals = [s for s in self.signals_queue if s['signal'] in ['SELL', 'SELL_CAUTION']]
        
        for signal in sell_signals:
            await self.execute_sell_signal(signal)
        
        # Clear processed signals
        self.signals_queue = [s for s in self.signals_queue 
                             if s not in buy_signals and s not in sell_signals]
    
    async def execute_buy_signal(self, signal):
        """Execute a buy signal"""
        ticker = signal['ticker']
        
        # Check if we already have a position
        if ticker in self.active_positions.values():
            print(f"  Skipping {ticker} - position already exists")
            return
        
        # Get current price
        current_price = await self.get_current_price(ticker)
        if not current_price:
            print(f"  Skipping {ticker} - no price data")
            return
        
        # Calculate position size
        position_size = self.calculate_position_size(signal['confidence'], signal['risk_score'])
        
        # Check if position size is reasonable
        if position_size < 1:
            print(f"  Skipping {ticker} - position size too small ({position_size})")
            return
        
        # Create position
        position_id = f"{ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.active_positions[position_id] = Position(
            ticker=ticker,
            quantity=position_size,
            entry_price=current_price,
            entry_time=datetime.now().isoformat(),
            stop_loss_price=current_price * 0.98,  # 2% stop loss
            take_profit_price=current_price * 1.05,  # 5% take profit
            status='ACTIVE'
        )
        
        self.execution_stats['executed_buys'] += 1
        print(f"  BUY EXECUTED: {ticker} - {position_size} shares at ${current_price:.2f}")
    
    async def execute_sell_signal(self, signal):
        """Execute a sell signal"""
        ticker = signal['ticker']
        
        # Find matching position
        position_to_close = None
        for pos_id, position in self.active_positions.items():
            if position.ticker == ticker and position.status == 'ACTIVE':
                position_to_close = pos_id
                break
        
        if position_to_close:
            position = self.active_positions[position_to_close]
            
            # Calculate P&L
            current_price = await self.get_current_price(ticker)
            pnl = (current_price - position.entry_price) * position.quantity
            
            # Close position
            position.status = 'CLOSED'
            position.exit_price = current_price
            position.exit_time = datetime.now().isoformat()
            position.exit_reason = f"Signal: {signal['signal']}"
            position.unrealized_pnl = pnl
            
            self.execution_stats['executed_sells'] += 1
            self.execution_stats['total_pnl'] += pnl
            
            print(f"  SELL EXECUTED: {ticker} - {position.quantity} shares at ${current_price:.2f} | P&L: ${pnl:.2f}")
    
    async def get_current_price(self, ticker: str) -> Optional[float]:
        """Get current price for a ticker"""
        try:
            ticker_data = yf.download(ticker, period='1d', progress=False)
            if not ticker_data.empty:
                return ticker_data['Close'].iloc[-1]
            return None
        except Exception as e:
            print(f"    Error getting price for {ticker}: {e}")
            return None
    
    def calculate_position_size(self, confidence: float, risk_score: float) -> int:
        """Calculate position size based on confidence and risk"""
        base_position = 10
        confidence_multiplier = 0.5 + (confidence * 1.5)
        risk_penalty = max(0.1, 1 - (risk_score / 20))
        
        position_size = int(base_position * confidence_multiplier * risk_penalty)
        return max(1, min(position_size, 50))  # Ensure reasonable bounds
    
    async def update_positions(self):
        """Update existing positions and check exit conditions"""
        print("  Updating active positions...")
        
        for position_id, position in list(self.active_positions.items()):
            if position.status != 'ACTIVE':
                continue
                
            current_price = await self.get_current_price(position.ticker)
            if not current_price:
                continue
                
            position.current_price = current_price
            position.unrealized_pnl = (current_price - position.entry_price) * position.quantity
            
            # Check stop-loss
            if current_price <= position.stop_loss_price:
                print(f"  STOP-LOSS TRIGGERED: {position.ticker} at ${current_price:.2f}")
                position.status = 'CLOSED'
                position.exit_price = current_price
                position.exit_time = datetime.now().isoformat()
                position.exit_reason = 'Stop-loss triggered'
            
            # Check take-profit
            elif current_price >= position.take_profit_price:
                print(f"  TAKE-PROFIT TRIGGERED: {position.ticker} at ${current_price:.2f}")
                position.status = 'CLOSED'
                position.exit_price = current_price
                position.exit_time = datetime.now().isoformat()
                position.exit_reason = 'Take-profit triggered'
    
    def calculate_portfolio_value(self) -> float:
        """Calculate total portfolio value"""
        total_value = 0
        for position in self.active_positions.values():
            if position.current_price:
                total_value += position.quantity * position.current_price
        return total_value
    
    def get_portfolio_summary(self) -> Dict:
        """Get comprehensive portfolio summary"""
        total_value = self.calculate_portfolio_value()
        total_pnl = sum(
            position.unrealized_pnl or 0 
            for position in self.active_positions.values()
            if position.status == 'ACTIVE'
        )
        
        positions_by_ticker = {}
        for position in self.active_positions.values():
            if position.status == 'ACTIVE':
                positions_by_ticker[position.ticker] = {
                    'quantity': position.quantity,
                    'entry_price': position.entry_price,
                    'current_price': position.current_price,
                    'pnl': position.unrealized_pnl or 0,
                    'stop_loss': position.stop_loss_price,
                    'take_profit': position.take_profit_price,
                    'status': position.status
                }
        
        return {
            'total_portfolio_value': total_value,
            'total_unrealized_pnl': total_pnl,
            'pnl_percentage': (total_pnl / (total_value - total_pnl) * 100) if (total_value - total_pnl) > 0 else 0,
            'active_positions': len([p for p in self.active_positions.values() if p.status == 'ACTIVE']),
            'closed_positions': len([p for p in self.active_positions.values() if p.status == 'CLOSED']),
            'positions_by_ticker': positions_by_ticker,
            'last_update': datetime.now().isoformat()
        }
    
    def get_trading_stats(self) -> Dict:
        """Get trading statistics"""
        total_trades = self.execution_stats['executed_buys'] + self.execution_stats['executed_sells']
        
        if total_trades == 0:
            return self.get_default_stats()
        
        win_rate = (self.execution_stats['executed_sells'] / total_trades) * 100
        
        return {
            'total_signals': self.execution_stats['total_signals'],
            'executed_trades': total_trades,
            'buy_trades': self.execution_stats['executed_buys'],
            'sell_trades': self.execution_stats['executed_sells'],
            'win_rate': win_rate,
            'total_pnl': self.execution_stats['total_pnl'],
            'avg_pnl_per_trade': self.execution_stats['total_pnl'] / total_trades if total_trades > 0 else 0,
            'last_update': datetime.now().isoformat()
        }
    
    def get_default_stats(self) -> Dict:
        """Get default trading statistics"""
        return {
            'total_signals': 0,
            'executed_trades': 0,
            'buy_trades': 0,
            'sell_trades': 0,
            'win_rate': 0,
            'total_pnl': 0,
            'avg_pnl_per_trade': 0,
            'last_update': datetime.now().isoformat()
        }
