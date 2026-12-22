"""Command line for long runs.   grader judge   |   grader report --help"""

from __future__ import annotations

import argparse
from pathlib import Path

from .judge import BASELINE, DEFAULT_MODEL, DEFAULT_URL, JudgeError, Ollama, judge, length_baseline
from .report import csv_export, html_report, json_export
from .store import Store

DB = Path("data/grader.db")
EXAMPLES = Path("data/examples.jsonl")


def run_judge(store: Store, model: str, url: str = DEFAULT_URL, progress=None) -> list[str]:
    """Score everything ``model`` has not scored yet. Safe to stop and restart.

    Returns messages for examples that failed. Stops at once if Ollama itself is unavailable.
    """
    client = Ollama(model, url)
    client.check()
    examples = store.examples().set_index("id")
    todo, failed = store.unrated(model), []
    for n, example_id in enumerate(todo, 1):
        row = examples.loc[example_id]
        try:
            rating, details = judge(client.ask, row["prompt"], row["response_a"],
                                    row["response_b"])
            store.save(example_id, model, "model", rating, details)
        except JudgeError as err:
            client.check()  # raises if the server has gone away
            failed.append(f"{example_id}: {err}")
        if progress:
            progress(n, len(todo))
    return failed


def run_baseline(store: Store) -> None:
    examples = store.examples().set_index("id")
    for example_id in store.unrated(BASELINE):
        row = examples.loc[example_id]
        rating, details = length_baseline(row["prompt"], row["response_a"], row["response_b"])
        store.save(example_id, BASELINE, "baseline", rating, details)


def main() -> None:
    p = argparse.ArgumentParser(prog="grader")
    p.add_argument("--db", type=Path, default=DB)
    sub = p.add_subparsers(dest="command", required=True)
    j = sub.add_parser("judge", help="score every example with a local model")
    j.add_argument("--model", default=DEFAULT_MODEL)
    j.add_argument("--url", default=DEFAULT_URL)
    sub.add_parser("baseline", help="score every example by length only")
    r = sub.add_parser("report", help="compare two raters")
    r.add_argument("first")
    r.add_argument("second")
    r.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    store = Store(a.db)
    if store.examples().empty:
        store.load_file(EXAMPLES)
    try:
        if a.command == "judge":
            failed = run_judge(store, a.model, a.url,
                               lambda n, total: print(f"\r{n}/{total}", end="", flush=True))
            print("\nDone.", *failed, sep="\n")
        elif a.command == "baseline":
            run_baseline(store)
        else:
            ratings = store.ratings()
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / "report.html").write_text(
                html_report(ratings, store.examples(), a.first, a.second), encoding="utf-8")
            (a.out / "ratings.csv").write_text(csv_export(ratings), encoding="utf-8")
            (a.out / "agreement.json").write_text(
                json_export(ratings, a.first, a.second), encoding="utf-8")
            print(f"Report is in {a.out}/")
    except (JudgeError, ValueError) as err:
        p.exit(1, f"{err}\n")


if __name__ == "__main__":
    main()
