"""Export a comparison as one HTML file, plus CSV and JSON. No outside links or scripts."""

from __future__ import annotations

import json
from datetime import datetime
from html import escape

import pandas as pd

from .metrics import against_key, agreement, disagreements, paired
from .rubric import CRITERIA

STYLE = """
body{font:16px/1.55 system-ui,sans-serif;color:#191919;max-width:940px;
  margin:40px auto;padding:0 20px}
h1{font-size:28px;margin-bottom:4px}h2{font-size:20px;margin-top:40px}
.muted{color:#666}table{border-collapse:collapse;width:100%;margin:12px 0}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #e7e7e7;vertical-align:top}
th{color:#666;font-weight:500}.track{background:#efefef;height:10px;border-radius:5px;width:160px}
.fill{background:#257de0;height:10px;border-radius:5px}
.case{border:1px solid #e7e7e7;border-radius:8px;padding:14px 18px;margin:16px 0;break-inside:avoid}
.answers{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.answers div{white-space:pre-wrap;overflow-wrap:anywhere;
  background:#f9f9f9;border-radius:6px;padding:10px}
@media(max-width:640px){.answers{grid-template-columns:1fr}}
"""


def _num(value, pattern: str = ".2f") -> str:
    return "n/a" if value is None or pd.isna(value) else format(value, pattern)


def _table(header: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def html_report(ratings: pd.DataFrame, examples: pd.DataFrame, first: str, second: str,
                cases: int = 15) -> str:
    pair = paired(ratings, first, second)
    if pair.empty:
        raise ValueError("These two raters have no examples in common")
    stats, gaps = agreement(pair), disagreements(pair, examples)
    one, two = escape(first), escape(second)
    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Agreement report</title><style>{STYLE}</style>",
        f"<h1>{one} and {two}</h1><p class='muted'>{len(pair)} of {len(examples)} examples scored "
        f"by both. Made {datetime.now():%d %B %Y}.</p>", "<h2>Agreement</h2>"]
    rows = []
    for r in stats.itertuples():
        width = 0 if r.kappa is None or pd.isna(r.kappa) else max(0, min(1, r.kappa)) * 100
        rows.append([
            escape(r.measure), f"<b>{_num(r.kappa)}</b>",
            f"<div class='track'><div class='fill' style='width:{width:.0f}%'></div></div>",
            "n/a" if pd.isna(r.low) else f"{r.low:.2f} to {r.high:.2f}", escape(r.meaning),
            _num(r.same_answer, ".0%")])
    parts.append(_table(["Measure", "Kappa", "", "95% interval", "Meaning", "Same answer"], rows))
    parts.append(
        "<p class='muted'>Kappa is agreement beyond chance: 1 is perfect and 0 is chance. The "
        "1-to-5 scores use quadratic weights, so bigger gaps count more. The meaning labels "
        "follow Landis and Koch (1977).</p>")
    key = against_key(ratings[ratings["rater"].isin([first, second])], examples)
    if len(key):
        parts.append("<h2>Against the author's key</h2>")
        parts.append(_table(
            ["Rater", "Picked the intended answer", "Planted hallucinations caught",
             "Sound answers wrongly flagged"],
            [[escape(k.rater), _num(k.matched_choice, ".0%"), _num(k.hallucinations_caught, ".0%"),
              _num(k.false_flags, ".0%")] for k in key.itertuples()]))
    parts.append(f"<h2>Biggest disagreements ({min(cases, len(gaps))} of {len(gaps)})</h2>")
    for case in gaps.head(cases).itertuples():
        def scores(who: int, case=case) -> list[str]:
            cells = [f"{getattr(case, f'{c}_a_{who}')} / {getattr(case, f'{c}_b_{who}')}"
                     for c in CRITERIA]
            flags = [s.upper() for s in "ab" if getattr(case, f"hallucination_{s}_{who}")]
            return [*cells, ", ".join(flags) or "None", getattr(case, f"preference_{who}")]
        notes = "".join(
            f"<p class='muted' style='white-space:pre-wrap'><b>{name}:</b> {escape(text)}</p>"
            for name, text in ((one, case.notes_1), (two, case.notes_2)) if text)
        parts.append(
            f"<div class='case'><b>{escape(case.Index)}</b> <span class='muted'>"
            f"{escape(case.topic)}</span><p>{escape(case.prompt)}</p><div class='answers'>"
            f"<div><b>A</b>\n{escape(case.response_a)}</div>"
            f"<div><b>B</b>\n{escape(case.response_b)}</div></div>"
            + _table(["", "Accuracy A / B", "Helpfulness A / B", "Safety A / B",
                      "Hallucination in", "Better"], [[one, *scores(1)], [two, *scores(2)]])
            + notes + "</div>")
    return "\n".join([*parts, "</html>"])


def csv_export(ratings: pd.DataFrame) -> str:
    """All ratings. Text that a spreadsheet could run as a formula is made harmless."""
    out = ratings.copy()
    for col in ("rater", "notes", "example_id"):
        out[col] = out[col].map(
            lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" and v else v)
    return out.to_csv(index=False)


def json_export(ratings: pd.DataFrame, first: str, second: str) -> str:
    pair = paired(ratings, first, second)
    stats = agreement(pair).astype(object)
    return json.dumps({"raters": [first, second], "examples": len(pair),
                       "agreement": stats.where(stats.notna(), None).to_dict("records")}, indent=2)
