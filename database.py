import sqlite3
from datetime import datetime
import os

DB_FILE = "ewaste_data.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item TEXT,
            confidence REAL,
            source TEXT,
            timestamp TEXT
        )
    ''')
    conn.commit()
    conn.close()

def insert_detection(item, confidence, source="unknown"):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "INSERT INTO detections (item, confidence, source, timestamp) VALUES (?, ?, ?, ?)",
        (item, confidence, source, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()

def get_summary():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT item, COUNT(*) FROM detections GROUP BY item")
    data = c.fetchall()
    conn.close()
    return data

def get_timeline():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT timestamp FROM detections ORDER BY timestamp ASC")
    data = [row[0] for row in c.fetchall()]
    conn.close()
    return data
