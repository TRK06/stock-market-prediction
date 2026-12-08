from flask import Blueprint, request, jsonify
import pandas as pd
import numpy as np

from predict import predict_ticker, load_prediction_pipeline
from utils.portfolio import suggest_portfolio
from utils.db import log_prediction, get_recent_predictions
from utils.nifty50 import NIFTY_50_STOCKS

api_bp = Blueprint('api', __name__)

@api_bp.route('/stocks/nifty50', methods=['GET'])
def get_nifty50_stocks():
    """
    Returns the comprehensive list of real NIFTY 50 companies and benchmark indices.
    """
    return jsonify({
        "status": "success",
        "total": len(NIFTY_50_STOCKS),
        "data": NIFTY_50_STOCKS
    })

@api_bp.route('/predict', methods=['GET'])
def predict():
    """
    GET /predict?ticker=RELIANCE or ticker=nifty50
    Calculates stock prediction recommendation, confidence, risk levels, and SHAP features.
    Logs the query in the SQLite database.
    """
    ticker = request.args.get('ticker')
    if not ticker:
        return jsonify({"status": "error", "message": "Missing 'ticker' parameter"}), 400
        
    ticker = ticker.strip().upper()
    try:
        pred_res, _ = predict_ticker(ticker)
        
        # Log to SQLite DB for audit/history
        log_prediction(
            ticker=pred_res.get('symbol', ticker),
            price=pred_res['current_price'],
            recommendation=pred_res['recommendation'],
            confidence=pred_res['confidence'],
            risk_score=pred_res['risk_score'],
            risk_category=pred_res['risk_category']
        )
        
        return jsonify({
            "status": "success",
            "data": pred_res
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Failed to predict for ticker {ticker}: {str(e)}"
        }), 400

@api_bp.route('/history', methods=['GET'])
def get_history():
    """
    GET /history?ticker=RELIANCE (Returns historical stock market pricing and indicators for charts)
    GET /history (Without ticker: Returns sqlite search log database history)
    """
    ticker = request.args.get('ticker')
    
    # Dual Purpose: If ticker is not provided, return DB request history logs
    if not ticker:
        logs = get_recent_predictions(limit=50)
        return jsonify({
            "status": "success",
            "type": "database_logs",
            "data": logs
        })
        
    ticker = ticker.strip().upper()
    try:
        # Fetch data and indicators using inference module
        pred_res, indicators_df = predict_ticker(ticker)
        
        # Select the last 150 trading days for dashboard charting
        chart_df = indicators_df.tail(150)
        
        chart_data = []
        for idx, row in chart_df.iterrows():
            # Handle float conversions and check for NaNs to prevent invalid JSON
            chart_data.append({
                'date': idx.strftime('%Y-%m-%d'),
                'open': float(row['Open']),
                'high': float(row['High']),
                'low': float(row['Low']),
                'close': float(row['Close']),
                'volume': int(row['Volume']),
                'sma20': float(row['SMA_20']) if not pd.isna(row['SMA_20']) else None,
                'sma50': float(row['SMA_50']) if not pd.isna(row['SMA_50']) else None,
                'ema12': float(row['EMA_12']) if not pd.isna(row['EMA_12']) else None,
                'ema26': float(row['EMA_26']) if not pd.isna(row['EMA_26']) else None,
                'rsi14': float(row['RSI_14']) if not pd.isna(row['RSI_14']) else None,
                'macd': float(row['MACD']) if not pd.isna(row['MACD']) else None,
                'macd_signal': float(row['MACD_Signal']) if not pd.isna(row['MACD_Signal']) else None,
                'macd_hist': float(row['MACD_Hist']) if not pd.isna(row['MACD_Hist']) else None,
                'bb_upper': float(row['BB_Upper']) if not pd.isna(row['BB_Upper']) else None,
                'bb_middle': float(row['BB_Middle']) if not pd.isna(row['BB_Middle']) else None,
                'bb_lower': float(row['BB_Lower']) if not pd.isna(row['BB_Lower']) else None,
                'stoch_k': float(row['Stoch_K']) if not pd.isna(row['Stoch_K']) else None,
                'stoch_d': float(row['Stoch_D']) if not pd.isna(row['Stoch_D']) else None,
            })
            
        return jsonify({
            "status": "success",
            "type": "market_history",
            "ticker": pred_res.get('ticker', ticker),
            "symbol": pred_res.get('symbol', ticker),
            "company_name": pred_res.get('company_name', ticker),
            "currency": pred_res.get('currency', '₹'),
            "data": chart_data
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Failed to retrieve history for {ticker}: {str(e)}"
        }), 400

@api_bp.route('/recommend', methods=['POST'])
def recommend():
    """
    POST /recommend
    Body JSON: { "tickers": ["AAPL", "MSFT", "GOOGL", "TSLA"] }
    Retrieves latest price predictions for all, and suggests an optimized portfolio.
    """
    try:
        req_data = request.get_json() or {}
        tickers = req_data.get('tickers', [])
        
        if not tickers:
            return jsonify({"status": "error", "message": "Body must contain a list of 'tickers'"}), 400
            
        ticker_signals = {}
        historical_data = {}
        predictions_details = {}
        
        for ticker in tickers:
            ticker = ticker.strip().upper()
            try:
                pred_res, df = predict_ticker(ticker)
                ticker_signals[ticker] = pred_res['recommendation']
                historical_data[ticker] = df
                predictions_details[ticker] = pred_res
                
                # Log to DB
                log_prediction(
                    ticker=ticker,
                    price=pred_res['current_price'],
                    recommendation=pred_res['recommendation'],
                    confidence=pred_res['confidence'],
                    risk_score=pred_res['risk_score'],
                    risk_category=pred_res['risk_category']
                )
            except Exception as e:
                print(f"Error predicting for {ticker} during batch recommend: {e}")
                
        if not ticker_signals:
            return jsonify({
                "status": "error", 
                "message": "Could not successfully compute predictions for any of the provided tickers."
            }), 400
            
        # Get diversified portfolio recommendation
        portfolio_res = suggest_portfolio(ticker_signals, historical_data)
        
        return jsonify({
            "status": "success",
            "data": {
                "predictions": predictions_details,
                "portfolio": portfolio_res
            }
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Server error processing portfolio recommendation: {str(e)}"
        }), 500
