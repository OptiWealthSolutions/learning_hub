import sqlite3
import pandas as pd
import datetime

DB_PATH = "gex_history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS gex_history (
            date TEXT,
            ticker TEXT,
            spot REAL,
            zero_gamma REAL,
            take_profit REAL,
            stop_loss REAL,
            PRIMARY KEY (date, ticker)
        )
    """)
    conn.commit()
    conn.close()

def save_gex_metrics(ticker: str, spot: float, zero_gamma: float, tp: float, sl: float):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    
    # Insert or replace avoids duplicates for the same day
    cursor.execute("""
        INSERT OR REPLACE INTO gex_history (date, ticker, spot, zero_gamma, take_profit, stop_loss)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (today, ticker, spot, zero_gamma, tp, sl))
    
    conn.commit()
    conn.close()

def get_gex_history(ticker: str) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM gex_history WHERE ticker = ? ORDER BY date ASC", conn, params=(ticker,))
    conn.close()
    if not df.empty:
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
    return df
