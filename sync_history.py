import os
import sqlite3
from datetime import datetime
from database import DatabaseManager
import config

def sync_existing_alerts():
    db = DatabaseManager(config.DB_PATH)
    alerts_dir = config.ALERTS_DIR
    
    if not os.path.exists(alerts_dir):
        print(f"Alerts directory {alerts_dir} not found.")
        return

    print(f"Scanning {alerts_dir} for existing recordings...")
    count = 0
    for filename in os.listdir(alerts_dir):
        if filename.endswith('.avi'):
            # Check if already in DB
            with db._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT id FROM alerts WHERE video_path = ?', (filename,))
                if cursor.fetchone():
                    continue
            
            # Simple metadata extraction from filename or file stat
            filepath = os.path.join(alerts_dir, filename)
            timestamp = datetime.fromtimestamp(os.path.getmtime(filepath)).strftime('%Y-%m-%d %H:%M:%S')
            
            # Insert into DB
            db.add_alert(
                alert_type="LEGACY",
                violence_score=0.5, # Default for legacy
                people_count=1,
                explanation="Historical recording imported from disk",
                video_path=filename,
                details={"imported": True}
            )
            count += 1
            print(f"Imported: {filename}")

    print(f"\nDone! Successfully imported {count} legacy recordings into the database.")

if __name__ == "__main__":
    sync_existing_alerts()
