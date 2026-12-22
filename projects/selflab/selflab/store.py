"""SQLite result store."""
from __future__ import annotations
import sqlite3


class Store:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS runs(
            campaign TEXT, round INTEGER, plate TEXT, well TEXT,
            enzyme_ul REAL, substrate_ul REAL, temp_c REAL, signal REAL)""")

    def add(self, campaign, round_, plate, well, cond, signal):
        self.db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
                        (campaign, round_, plate, well, *map(float, cond), float(signal)))
        self.db.commit()

    def best(self, campaign):
        return self.db.execute("""SELECT enzyme_ul, substrate_ul, temp_c, signal FROM runs
                                  WHERE campaign=? ORDER BY signal DESC LIMIT 1""", (campaign,)).fetchone()

    def count(self, campaign=None):
        q, a = ("SELECT COUNT(*) FROM runs WHERE campaign=?", (campaign,)) if campaign else ("SELECT COUNT(*) FROM runs", ())
        return self.db.execute(q, a).fetchone()[0]
