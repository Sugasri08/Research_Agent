"""Long-term memory: keeps every source found, in a local SQLite file."""
import re
import sqlite3
from contextlib import closing

DB = "memory.db"


def _connect():
    db = sqlite3.connect(DB)
    db.execute("CREATE TABLE IF NOT EXISTS sources (url TEXT PRIMARY KEY, title TEXT, text TEXT)")
    return db


def save_sources(sources):
    with closing(_connect()) as db, db:
        db.executemany("INSERT OR REPLACE INTO sources VALUES (:url, :title, :text)", sources)


def search_memory(query):
    """Return up to 3 saved sources that share the most words with the query."""
    words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 3}
    with closing(_connect()) as db:
        rows = db.execute("SELECT url, title, text FROM sources").fetchall()
    scored = [(sum(w in f"{title} {text}".lower() for w in words), url, title, text)
              for url, title, text in rows]
    return [{"url": url, "title": title, "text": text}
            for score, url, title, text in sorted(scored, reverse=True)[:3] if score]
