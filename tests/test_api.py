import pytest
import json
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np

# Import app configuration and routes
from app import app, initialize_application

@pytest.fixture
def client():
    """
    Fixture initializing the Flask test client and SQLite.
    """
    initialize_application()
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

@patch('api.routes.predict_ticker')
def test_predict_endpoint(mock_predict, client):
    """
    Test GET /api/predict?ticker=AAPL returns correctly mocked recommendations.
    """
    mock_predict.return_value = ({
        'ticker': 'AAPL',
        'date': '2026-07-20',
        'current_price': 150.0,
        'change': 2.5,
        'change_pct': 1.69,
        'recommendation': 'BUY',
        'confidence': 85.0,
        'risk_score': 3.5,
        'risk_category': 'Low Risk',
        'model_used': 'RandomForest',
        'shap_values': {'RSI_14': 0.12},
        'features': {'RSI_14': 45.0}
    }, None)
    
    response = client.get('/api/predict?ticker=AAPL')
    assert response.status_code == 200
    res_json = json.loads(response.data)
    assert res_json['status'] == 'success'
    assert res_json['data']['ticker'] == 'AAPL'
    assert res_json['data']['recommendation'] == 'BUY'
    assert res_json['data']['confidence'] == 85.0

def test_predict_endpoint_missing_ticker(client):
    """
    Test GET /api/predict with missing query parameter returns 400.
    """
    response = client.get('/api/predict')
    assert response.status_code == 400
    res_json = json.loads(response.data)
    assert res_json['status'] == 'error'

@patch('api.routes.predict_ticker')
def test_history_endpoint_with_ticker(mock_predict, client, sample_ohlcv):
    """
    Test GET /api/history?ticker=AAPL returns time-series columns for chart.js.
    """
    # Create indicators-ready mock df
    df = sample_ohlcv.copy()
    df['SMA_20'] = df['Close'].rolling(20).mean()
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['EMA_12'] = df['Close']
    df['EMA_26'] = df['Close']
    df['RSI_14'] = 50.0
    df['MACD'] = 0.0
    df['MACD_Signal'] = 0.0
    df['MACD_Hist'] = 0.0
    df['BB_Upper'] = 110.0
    df['BB_Middle'] = 100.0
    df['BB_Lower'] = 90.0
    df['Stoch_K'] = 50.0
    df['Stoch_D'] = 50.0
    
    mock_predict.return_value = ({}, df)
    
    response = client.get('/api/history?ticker=AAPL')
    assert response.status_code == 200
    res_json = json.loads(response.data)
    assert res_json['status'] == 'success'
    assert res_json['type'] == 'market_history'
    assert res_json['ticker'] == 'AAPL'
    assert len(res_json['data']) > 0
    assert 'sma20' in res_json['data'][0]

def test_history_endpoint_without_ticker(client):
    """
    Test GET /api/history returns request audit trail log history.
    """
    response = client.get('/api/history')
    assert response.status_code == 200
    res_json = json.loads(response.data)
    assert res_json['status'] == 'success'
    assert res_json['type'] == 'database_logs'
    assert isinstance(res_json['data'], list)

@patch('api.routes.predict_ticker')
@patch('api.routes.suggest_portfolio')
def test_recommend_endpoint(mock_suggest, mock_predict, client):
    """
    Test POST /api/recommend returns diversification portfolio breakdowns.
    """
    mock_predict.return_value = ({
        'ticker': 'AAPL',
        'current_price': 150.0,
        'recommendation': 'BUY',
        'confidence': 80.0,
        'risk_score': 3.0,
        'risk_category': 'Low Risk'
    }, pd.DataFrame())
    
    mock_suggest.return_value = {
        'portfolio': [{'ticker': 'AAPL', 'signal': 'BUY', 'sector': 'Technology', 'weight': 100.0}],
        'sector_breakdown': {'Technology': 100.0},
        'message': 'Success'
    }
    
    body = {"tickers": ["AAPL"]}
    response = client.post(
        '/api/recommend',
        data=json.dumps(body),
        content_type='application/json'
    )
    
    assert response.status_code == 200
    res_json = json.loads(response.data)
    assert res_json['status'] == 'success'
    assert 'portfolio' in res_json['data']
    assert res_json['data']['portfolio']['portfolio'][0]['ticker'] == 'AAPL'
