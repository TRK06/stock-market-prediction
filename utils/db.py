import os
import sqlite3
from datetime import datetime

DB_DIR = 'dataset'
DB_PATH = os.path.join(DB_DIR, 'predictions_history.db')

def get_db_connection():
    """
    Establish a connection to the SQLite database.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Returns rows as dictionaries
    return conn

def init_db():
    """
    Initialize the SQLite database schema if it doesn't exist.
    """
    os.makedirs(DB_DIR, exist_ok=True)
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create table for recommendation logs
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS recommendation_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            ticker TEXT NOT NULL,
            price REAL NOT NULL,
            recommendation TEXT NOT NULL,
            confidence REAL NOT NULL,
            risk_score REAL NOT NULL,
            risk_category TEXT NOT NULL
        )
    ''')
    
    conn.commit()
    conn.close()
    print("SQLite Database initialized successfully.")

def log_prediction(ticker, price, recommendation, confidence, risk_score, risk_category):
    """
    Log a calculated recommendation to the SQLite database.
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        cursor.execute('''
            INSERT INTO recommendation_logs (timestamp, ticker, price, recommendation, confidence, risk_score, risk_category)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (timestamp, ticker.upper(), price, recommendation, confidence, risk_score, risk_category))
        
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error logging prediction to database: {e}")

def get_recent_predictions(limit=10):
    """
    Fetch the most recent predictions logged in the database.
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT timestamp, ticker, price, recommendation, confidence, risk_score, risk_category
            FROM recommendation_logs
            ORDER BY id DESC
            LIMIT ?
        ''', (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    except Exception as e:
        print(f"Error reading prediction logs: {e}")
        return []
