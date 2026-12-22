"""SQLite storage. One file on your laptop holds everything."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import fields
from pathlib import Path

import pandas as pd

from .rubric import Rating

EXAMPLE_FIELDS = ("id", "topic", "prompt", "response_a", "response_b")
KEY_FIELDS = ("intended_better", "planted_flaw", "flawed_response", "author_note")
RATING_FIELDS = tuple(f.name for f in fields(Rating))

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS examples (
    id TEXT PRIMARY KEY, topic TEXT NOT NULL, prompt TEXT NOT NULL,
    response_a TEXT NOT NULL, response_b TEXT NOT NULL,
    {", ".join(f"{k} TEXT" for k in KEY_FIELDS)}
);
CREATE TABLE IF NOT EXISTS ratings (
    example_id TEXT NOT NULL REFERENCES examples(id),
    rater TEXT NOT NULL,
    rater_type TEXT NOT NULL CHECK (rater_type IN ('human', 'model', 'baseline')),
    {", ".join(f"{f} NOT NULL" for f in RATING_FIELDS)},
    details TEXT NOT NULL DEFAULT '{{}}',
    rated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (example_id, rater)
);
"""


def parse_examples(text: str) -> list[dict]:
    """Read JSON Lines. Raises ValueError that names the bad line."""
    rows, seen = [], set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as err:
            raise ValueError(f"Line {number} is not valid JSON: {err.msg}") from err
        if not isinstance(row, dict):
            raise ValueError(f"Line {number} is not a JSON object")
        missing = [f for f in EXAMPLE_FIELDS if f != "topic" and not str(row.get(f) or "").strip()]
        if missing:
            raise ValueError(f"Line {number} is missing {', '.join(missing)}")
        row = {k: None if row.get(k) is None else str(row[k]) for k in EXAMPLE_FIELDS + KEY_FIELDS}
        row["topic"] = row["topic"] or "none"
        if row["id"] in seen:
            raise ValueError(f"Line {number} repeats the id {row['id']}")
        seen.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError("The file has no examples")
    return rows


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con, con:
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def add_examples(self, rows: list[dict]) -> int:
        """Add new examples. Existing ids are left alone so their ratings stay valid."""
        cols = EXAMPLE_FIELDS + KEY_FIELDS
        sql = (f"INSERT OR IGNORE INTO examples ({', '.join(cols)}) "
               f"VALUES ({', '.join('?' * len(cols))})")
        with closing(self._connect()) as con, con:
            before = con.total_changes
            con.executemany(sql, [[r.get(c) for c in cols] for r in rows])
            return con.total_changes - before

    def load_file(self, path: str | Path) -> int:
        return self.add_examples(parse_examples(Path(path).read_text(encoding="utf-8")))

    def save(self, example_id: str, rater: str, rater_type: str, rating: Rating,
             details: dict | None = None) -> None:
        if not rater.strip():
            raise ValueError("Rater name is empty")
        cols = ("example_id", "rater", "rater_type", *RATING_FIELDS, "details")
        with closing(self._connect()) as con, con:
            taken = con.execute("SELECT rater_type FROM ratings WHERE rater = ? LIMIT 1",
                                (rater,)).fetchone()
            if taken and taken[0] != rater_type:
                raise ValueError(f"The name {rater} is already used by a {taken[0]} rater")
            con.execute(
                f"INSERT OR REPLACE INTO ratings ({', '.join(cols)}) "
                f"VALUES ({', '.join('?' * len(cols))})",
                [example_id, rater, rater_type, *rating.as_dict().values(),
                 json.dumps(details or {})])

    def _frame(self, sql: str, args: tuple = ()) -> pd.DataFrame:
        with closing(self._connect()) as con:
            return pd.read_sql_query(sql, con, params=args)

    def examples(self) -> pd.DataFrame:
        return self._frame("SELECT * FROM examples ORDER BY id")

    def ratings(self, rater: str | None = None) -> pd.DataFrame:
        if rater is None:
            return self._frame("SELECT * FROM ratings ORDER BY example_id, rater")
        return self._frame("SELECT * FROM ratings WHERE rater = ? ORDER BY example_id", (rater,))

    def raters(self) -> pd.DataFrame:
        return self._frame("SELECT rater, rater_type, COUNT(*) AS rated FROM ratings "
                           "GROUP BY rater, rater_type ORDER BY rater_type, rater")

    def unrated(self, rater: str) -> list[str]:
        return self._frame(
            "SELECT id FROM examples WHERE id NOT IN "
            "(SELECT example_id FROM ratings WHERE rater = ?) ORDER BY id", (rater,))["id"].tolist()

    def delete_rater(self, rater: str) -> None:
        with closing(self._connect()) as con, con:
            con.execute("DELETE FROM ratings WHERE rater = ?", (rater,))
