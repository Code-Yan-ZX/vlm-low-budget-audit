"""Durable request journal and unique completed results for the full study."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


class Journal:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('PRAGMA busy_timeout=30000')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS attempts(
            attempt_id INTEGER PRIMARY KEY,kind TEXT NOT NULL,id TEXT NOT NULL,
            arm TEXT NOT NULL,repeat INTEGER NOT NULL,cap INTEGER NOT NULL,
            started_unix REAL NOT NULL,finished_unix REAL,status TEXT NOT NULL,
            payload_json TEXT);
          CREATE INDEX IF NOT EXISTS attempts_key ON attempts(kind,id,arm,repeat,cap);
          CREATE TABLE IF NOT EXISTS records(
            record_id INTEGER PRIMARY KEY,kind TEXT NOT NULL,id TEXT NOT NULL,
            dataset TEXT NOT NULL,parent TEXT NOT NULL,arm TEXT NOT NULL,
            repeat INTEGER NOT NULL,cap INTEGER NOT NULL,payload_json TEXT NOT NULL,
            UNIQUE(kind,id,arm,repeat,cap));
          CREATE INDEX IF NOT EXISTS records_kind_arm ON records(kind,arm,dataset);
          CREATE TABLE IF NOT EXISTS events(
            event_id INTEGER PRIMARY KEY,unix REAL NOT NULL,kind TEXT NOT NULL,payload_json TEXT NOT NULL);
        ''')

    @staticmethod
    def key(kind, item, arm, repeat, cap):
        return kind, item['id'], arm, repeat, cap

    def has(self, key):
        return self.db.execute('SELECT 1 FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?', key).fetchone() is not None

    def attempt_count(self, key=None):
        if key is None:
            return self.db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0]
        return self.db.execute('SELECT COUNT(*) FROM attempts WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?', key).fetchone()[0]

    def begin(self, key):
        cur = self.db.execute('INSERT INTO attempts(kind,id,arm,repeat,cap,started_unix,status) VALUES(?,?,?,?,?,?,?)',
                              (*key, time.time(), 'started'))
        return cur.lastrowid

    def finish(self, attempt_id, key, item, payload, status, qualified):
        body = dumps(payload)
        self.db.execute('BEGIN IMMEDIATE')
        try:
            updated = self.db.execute('''UPDATE attempts SET finished_unix=?,status=?,payload_json=?
                WHERE attempt_id=? AND status=? AND kind=? AND id=? AND arm=? AND repeat=? AND cap=?''',
                (time.time(), status, body, attempt_id, 'started', *key))
            if updated.rowcount != 1:
                raise ValueError('Attempt ID/key/state does not match the completed request')
            if qualified:
                kind, identity, arm, repeat, cap = key
                self.db.execute('INSERT INTO records(kind,id,dataset,parent,arm,repeat,cap,payload_json) VALUES(?,?,?,?,?,?,?,?)',
                                (kind, identity, item['dataset'], item['parent'], arm, repeat, cap, body))
            self.db.execute('COMMIT')
        except BaseException:
            self.db.execute('ROLLBACK')
            raise

    def qualify(self, attempt_id, key, item):
        """Promote an already durable raw return, after caller integrity checks."""
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row = self.db.execute('''SELECT payload_json FROM attempts
                WHERE attempt_id=? AND status='returned_unvalidated'
                AND kind=? AND id=? AND arm=? AND repeat=? AND cap=?''', (attempt_id, *key)).fetchone()
            if row is None or item['id'] != key[1]:
                raise ValueError('Cannot qualify missing, mismatched or previously promoted raw return')
            payload = json.loads(row[0])
            if any(payload.get(k) != item[k] for k in ('id', 'dataset', 'parent')):
                raise ValueError('Raw return identity differs from manifest')
            kind, identity, arm, repeat, cap = key
            self.db.execute('INSERT INTO records(kind,id,dataset,parent,arm,repeat,cap,payload_json) VALUES(?,?,?,?,?,?,?,?)',
                            (kind, identity, item['dataset'], item['parent'], arm, repeat, cap, row[0]))
            self.db.execute("UPDATE attempts SET status='qualified' WHERE attempt_id=?", (attempt_id,))
            self.db.execute('COMMIT')
        except BaseException:
            self.db.execute('ROLLBACK')
            raise

    def mark_unqualified(self, attempt_id, reason):
        changed = self.db.execute("UPDATE attempts SET status=? WHERE attempt_id=? AND status='returned_unvalidated'",
                                  (reason, attempt_id))
        if changed.rowcount != 1:
            raise ValueError('Cannot classify an attempt outside returned_unvalidated state')

    def put(self, key, value, *, immutable=False):
        prior = self.get(key)
        if immutable and prior is not None and prior != value:
            raise ValueError('Immutable journal metadata changed: ' + key)
        self.db.execute('INSERT INTO metadata(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                        (key, dumps(value)))

    def get(self, key, default=None):
        row = self.db.execute('SELECT value FROM metadata WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def event(self, kind, value):
        self.db.execute('INSERT INTO events(unix,kind,payload_json) VALUES(?,?,?)', (time.time(), kind, dumps(value)))

    def counts(self):
        return dict(self.db.execute('SELECT kind,COUNT(*) FROM records GROUP BY kind').fetchall())

    def interrupt_orphans(self):
        rows = self.db.execute('SELECT attempt_id FROM attempts WHERE status=?', ('started',)).fetchall()
        for (identity,) in rows:
            self.db.execute('UPDATE attempts SET status=?,finished_unix=? WHERE attempt_id=?',
                            ('interrupted_previous_owner', time.time(), identity))
        if rows:
            self.event('orphaned_requests_preserved', {'attempt_ids': [r[0] for r in rows]})
        return [r[0] for r in rows]

    def close(self):
        self.db.execute('PRAGMA wal_checkpoint(PASSIVE)')
        self.db.close()
