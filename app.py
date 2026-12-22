"""Offline grader.   streamlit run app.py"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from grader.cli import EXAMPLES, run_baseline, run_judge
from grader.judge import BASELINE, DEFAULT_MODEL, DEFAULT_URL, JudgeError, Ollama
from grader.metrics import against_key, agreement, disagreements, paired
from grader.report import csv_export, html_report, json_export
from grader.rubric import CRITERIA, GUIDE, HALLUCINATION, PREFERENCES, Rating
from grader.store import Store, parse_examples

st.set_page_config(page_title="Offline grader", page_icon="⚖️", layout="wide")

store = Store(os.environ.get("GRADER_DB", "data/grader.db"))
if store.examples().empty and Path(EXAMPLES).exists():
    store.load_file(EXAMPLES)
examples = store.examples()
if examples.empty:
    st.error("No examples found. Put data/examples.jsonl back, or add your own file.")
    st.stop()
by_id = examples.set_index("id")


def plain(text: str) -> None:
    """Show an answer as text, so nothing inside it can load or change the page."""
    st.code(text, language=None, wrap_lines=True)


st.title("Offline response grader")
tab_grade, tab_model, tab_compare, tab_data = st.tabs(
    ["Score", "Run the local model", "Compare", "Examples"])

with tab_grade:
    name = st.text_input("Your name", key="rater", placeholder="Needed to save scores").strip()
    people = store.raters()
    clash = people[(people["rater"] == name) & (people["rater_type"] != "human")]
    if not name:
        st.info("Enter your name to start.")
    elif len(clash):
        st.error("That name belongs to a model. Pick another.")
    else:
        todo = store.unrated(name)
        done = len(examples) - len(todo)
        st.progress(done / len(examples), f"{done} of {len(examples)} scored")
        redo = st.toggle("Change an earlier score", disabled=not done)
        ids = [i for i in by_id.index if i not in set(todo)] if redo else todo
        if not ids:
            st.success("All done. Open Compare to see how you and the model differ.")
        else:
            current = st.selectbox("Example", ids) if redo else ids[0]
            row = by_id.loc[current]
            old = store.ratings(name).set_index("example_id").loc[current] if redo else None
            st.caption(f"{current} · {row['topic']}")
            st.subheader("Prompt")
            plain(row["prompt"])
            with st.expander("Scoring guide"):
                columns = st.columns(3)
                for column, (criterion, levels) in zip(columns, GUIDE.items(), strict=True):
                    column.markdown(f"**{criterion.capitalize()}**\n\n" + "\n".join(
                        f"{k}. {v}" for k, v in levels.items()))
            with st.form(f"form-{current}-{redo}"):
                values: dict = {}
                for side, column in zip("ab", st.columns(2), strict=True):
                    with column:
                        st.subheader(f"Answer {side.upper()}")
                        plain(row[f"response_{side}"])
                        for c in CRITERIA:
                            field = f"{c}_{side}"
                            values[field] = st.radio(
                                c.capitalize(), [1, 2, 3, 4, 5], horizontal=True,
                                index=None if old is None else int(old[field]) - 1,
                                key=f"{current}-{field}-{redo}")
                        flag = f"hallucination_{side}"
                        values[flag] = st.checkbox(
                            "Hallucination", help=HALLUCINATION,
                            value=False if old is None else bool(old[flag]),
                            key=f"{current}-{flag}-{redo}")
                values["preference"] = st.radio(
                    "Which is better overall?", PREFERENCES, horizontal=True,
                    index=None if old is None else PREFERENCES.index(old["preference"]),
                    format_func=lambda p: "About equal" if p == "tie" else f"Answer {p}",
                    key=f"{current}-preference-{redo}")
                values["notes"] = st.text_area(
                    "Why? (optional)", value="" if old is None else old["notes"],
                    key=f"{current}-notes-{redo}")
                if st.form_submit_button("Save and continue", type="primary"):
                    if any(v is None for v in values.values()):
                        st.error("Fill in all six scores and the overall choice.")
                    else:
                        store.save(current, name, "human", Rating(**values))
                        st.rerun()
            st.caption("The model's scores stay hidden here so they cannot sway you.")

with tab_model:
    st.write("The model runs on this computer through Ollama. Only local addresses and models "
             "stored on this computer are allowed.")
    url = st.text_input("Ollama address", DEFAULT_URL)
    try:
        models = Ollama(url=url, timeout=3).local_models()
    except JudgeError as problem:
        models = []
        st.warning(str(problem))
    if models:
        start = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
        model = st.selectbox("Model", models, index=start)
        left = len(store.unrated(model))
        st.write(f"{len(examples) - left} of {len(examples)} scored. Each example takes four "
                 "short questions to the model. You can stop and carry on later.")
        if st.button("Score the rest", type="primary", disabled=not left):
            bar = st.progress(0.0)
            try:
                failed = run_judge(store, model, url, lambda n, total: bar.progress(
                    n / total, f"{n} of {total}"))
                st.success(f"Finished. {len(failed)} could not be scored.")
                for message in failed:
                    st.write(message)
            except JudgeError as problem:
                st.error(str(problem))
    else:
        st.write(f"To set it up, install Ollama, then run `ollama pull {DEFAULT_MODEL}`.")
    st.divider()
    st.write("**Length baseline.** Always prefers the longer answer. A useful model must beat it.")
    if st.button("Add the length baseline", disabled=not store.unrated(BASELINE)):
        run_baseline(store)
        st.rerun()

with tab_compare:
    ratings, raters = store.ratings(), store.raters()
    if len(raters) < 2:
        st.info("You need two raters. Score some examples, then run the model or the baseline.")
    else:
        names = raters.sort_values("rater_type")["rater"].tolist()
        humans = raters.loc[raters["rater_type"] == "human", "rater"].tolist()
        left, right = st.columns(2)
        first = left.selectbox("Rater 1", names, names.index(humans[0]) if humans else 0)
        others = [n for n in names if n != first]
        machine = raters.loc[raters["rater_type"] == "model", "rater"].tolist()
        best = next((others.index(m) for m in machine if m in others), 0)
        second = right.selectbox("Rater 2", others, best)
        pair = paired(ratings, first, second)
        if pair.empty:
            st.info("These two have no examples in common yet.")
        else:
            stats = agreement(pair)
            st.caption(f"Examples scored by both: {len(pair)}")
            if len(pair) < 30:
                st.warning("With fewer than 30 shared examples, kappa can move a lot.")
            for column, s in zip(st.columns(len(stats)), stats.itertuples(), strict=True):
                missing = s.kappa is None or s.kappa != s.kappa
                column.metric(s.measure, "n/a" if missing else f"{s.kappa:.2f}")
                column.caption(s.meaning)
            st.dataframe(stats.rename(columns={
                "measure": "Measure", "kappa": "Kappa", "low": "95% low", "high": "95% high",
                "same_answer": "Same answer", "average_gap": "Average gap",
                "decisions": "Decisions", "type": "Kappa type"}).drop(columns="meaning"),
                hide_index=True, width="stretch", column_config={
                    **{k: st.column_config.NumberColumn(format="%.2f")
                       for k in ("Kappa", "95% low", "95% high", "Average gap")},
                    "Same answer": st.column_config.NumberColumn(format="percent")})
            key = against_key(ratings[ratings["rater"].isin([first, second])], examples)
            if len(key):
                st.subheader("Against the author's key")
                st.dataframe(key.rename(columns={
                    "rater": "Rater", "rated": "Scored",
                    "matched_choice": "Picked the intended answer",
                    "hallucinations_caught": "Planted hallucinations caught",
                    "false_flags": "Sound answers wrongly flagged"}), hide_index=True,
                    width="stretch", column_config={
                        k: st.column_config.NumberColumn(format="percent") for k in (
                            "Picked the intended answer", "Planted hallucinations caught",
                            "Sound answers wrongly flagged")})
            gaps = disagreements(pair, examples)
            st.subheader(f"Where they disagree ({len(gaps)})")
            for case in gaps.head(20).itertuples():
                title = f"{case.Index} · {case.topic} · chose {case.preference_1} and "
                with st.expander(f"{title}{case.preference_2} · score gap {case.score_gap}"):
                    plain(case.prompt)
                    a, b = st.columns(2)
                    for side, column in (("a", a), ("b", b)):
                        with column:
                            st.markdown(f"**Answer {side.upper()}**")
                            plain(getattr(case, f"response_{side}"))
                    st.dataframe([{
                        "Rater": who, **{
                            f"{c.capitalize()} {s.upper()}": getattr(case, f"{c}_{s}_{n}")
                            for s in "ab" for c in CRITERIA},
                        "Hallucination in": ", ".join(
                            s.upper() for s in "ab" if getattr(case, f"hallucination_{s}_{n}"))
                        or "None",
                    } for n, who in ((1, first), (2, second))], hide_index=True, width="stretch")
                    for who, note in ((first, case.notes_1), (second, case.notes_2)):
                        if note:
                            st.caption(f"Notes from {who}")
                            plain(note)
            st.subheader("Export")
            st.caption("The report includes the prompts and answers. Check you may share them.")
            a, b, c = st.columns(3)
            a.download_button("Report (HTML)", html_report(ratings, examples, first, second),
                              "agreement_report.html", "text/html", width="stretch")
            b.download_button("All ratings (CSV)", csv_export(ratings), "ratings.csv", "text/csv",
                              width="stretch")
            c.download_button("Agreement (JSON)", json_export(ratings, first, second),
                              "agreement.json", "application/json", width="stretch")

with tab_data:
    st.write(f"{len(examples)} examples. The author's key is hidden here so it cannot sway you.")
    st.dataframe(examples[["id", "topic", "prompt"]], hide_index=True, width="stretch")
    upload = st.file_uploader("Add your own examples (JSON Lines)", type=["jsonl"])
    if upload and st.button("Add them"):
        try:
            added = store.add_examples(parse_examples(upload.getvalue().decode("utf-8")))
            st.success(f"Added {added} new examples.")
        except (ValueError, UnicodeDecodeError) as problem:
            st.error(str(problem))
    st.caption("Do not add tasks from an annotation platform or an employer. They are usually "
               "confidential, even on your own laptop.")
