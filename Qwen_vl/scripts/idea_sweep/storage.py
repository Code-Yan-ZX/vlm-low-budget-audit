"""Durable experiment state; completed calls survive interruption and resume."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from scripts.paired_pruning.artifacts import atomic_json, sha256


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS calls (phase TEXT,item TEXT,arm TEXT,cap INTEGER,block INTEGER,payload TEXT NOT NULL,PRIMARY KEY(phase,item,arm,cap,block))')
        self.db.commit()

    def has(self,phase,item,arm,cap=128,block=0):
        return self.db.execute('SELECT 1 FROM calls WHERE phase=? AND item=? AND arm=? AND cap=? AND block=?',
                              (phase,str(item),arm,cap,block)).fetchone() is not None

    def put(self,phase,item,arm,payload,cap=128,block=0):
        self.db.execute('INSERT INTO calls VALUES (?,?,?,?,?,?)',
                        (phase,str(item),arm,cap,block,json.dumps(payload,ensure_ascii=False,allow_nan=False)))
        self.db.commit()

    def rows(self,phase=None):
        query='SELECT phase,item,arm,cap,block,payload FROM calls'
        params=()
        if phase is not None: query+=' WHERE phase=?';params=(phase,)
        return [dict(phase=p,item=i,arm=a,cap=c,block=b,**json.loads(v)) for p,i,a,c,b,v in self.db.execute(query,params)]

    def count(self,phase=None):
        return len(self.rows(phase))

    def close(self):
        self.db.close()


def fingerprint(paths):
    return {str(Path(p).resolve()):sha256(p) for p in sorted(set(map(Path,paths)))}


def freeze_phase(run,phase,paths,extra):
    path=Path(run)/f'freeze_{phase}.json'
    content=dict(files=fingerprint(paths),**extra)
    content['sha256']=hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()
    atomic_json(path,content,frozen=True)
    return content


def verify_phase(frozen):
    for path,digest in frozen['files'].items():
        if sha256(path)!=digest:
            raise ValueError(f'Frozen phase source/input changed: {path}; use a new phase run')
