"""Cross-process daily admission quota, not provider token/currency accounting.

Uses an atomic SQLite write transaction. All workers must share one SQLite file
on the same host; not suitable for independent hosts or network filesystems.
"""
import os
import sqlite3
from datetime import datetime, timezone, timedelta

class DailyQuota:
    def __init__(self, path=None, limit=None):
        self.path = path or os.environ.get('CHAT_QUOTA_DB', 'chat_daily_quota.sqlite3')
        raw = limit if limit is not None else os.environ.get('CHAT_DAILY_REQUEST_LIMIT', '500')
        self.limit = int(raw)
        if self.limit < 1:
            raise ValueError('CHAT_DAILY_REQUEST_LIMIT must be >= 1')

    def admit(self):
        now = datetime.now(timezone.utc)
        day = now.date().isoformat()
        tomorrow = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), timezone.utc)
        retry = max(1, int((tomorrow - now).total_seconds()) + 1)
        with sqlite3.connect(self.path, timeout=10, isolation_level=None) as db:
            db.execute('PRAGMA busy_timeout=10000')
            db.execute('BEGIN IMMEDIATE')
            try:
                db.execute('CREATE TABLE IF NOT EXISTS daily_chat_admissions (day TEXT PRIMARY KEY, used INTEGER NOT NULL)')
                db.execute('DELETE FROM daily_chat_admissions WHERE day < ?', (day,))
                used = db.execute('SELECT used FROM daily_chat_admissions WHERE day=?', (day,)).fetchone()
                if used and used[0] >= self.limit:
                    db.execute('COMMIT')
                    return False, retry
                db.execute('INSERT INTO daily_chat_admissions(day,used) VALUES (?,1) ON CONFLICT(day) DO UPDATE SET used=used+1', (day,))
                db.execute('COMMIT')
                return True, 0
            except BaseException:
                db.execute('ROLLBACK')
                raise
