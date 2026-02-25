import sqlite3
import os
from datetime import datetime
import json

class DatabaseManager:
    def __init__(self, db_path="output/violence_detection.db"):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        """Create tables if they don't exist"""
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Alerts table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    alert_type TEXT NOT NULL,
                    violence_score REAL,
                    people_count INTEGER,
                    explanation TEXT,
                    video_path TEXT,
                    details TEXT
                )
            ''')
            
            # System stats table (optional, for history)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    avg_fps REAL,
                    total_alerts INTEGER
                )
            ''')
            
            conn.commit()

    def add_alert(self, alert_type, violence_score, people_count, explanation, video_path=None, details=None):
        """Insert a new alert into the database"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO alerts (alert_type, violence_score, people_count, explanation, video_path, details)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (
                    alert_type, 
                    violence_score, 
                    people_count, 
                    explanation, 
                    video_path, 
                    json.dumps(details) if details else None
                ))
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            print(f"Database error: {e}")
            return None

    def get_latest_alerts(self, limit=10):
        """Fetch the most recent alerts"""
        try:
            with self._get_connection() as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute('SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?', (limit,))
                rows = cursor.fetchall()
                
                alerts = []
                for row in rows:
                    alert = dict(row)
                    if alert['details']:
                        alert['details'] = json.loads(alert['details'])
                    alerts.append(alert)
                return alerts
        except Exception as e:
            print(f"Database error: {e}")
            return []

    def get_stats(self):
        """Get summary statistics from the database"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT COUNT(*) FROM alerts')
                total_alerts = cursor.fetchone()[0]
                
                cursor.execute('SELECT MAX(violence_score) FROM alerts')
                max_score = cursor.fetchone()[0]
                
                return {
                    'db_total_alerts': total_alerts,
                    'highest_recorded_score': max_score
                }
        except Exception as e:
            print(f"Database error: {e}")
            return {'db_total_alerts': 0, 'highest_recorded_score': 0}
