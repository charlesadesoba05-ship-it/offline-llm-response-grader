import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from fake_ollama import fake_ollama
from sklearn.metrics import cohen_kappa_score

from grader import judge as j
from grader.cli import run_baseline, run_judge
from grader.metrics import against_key, agreement, describe, disagreements, kappa, paired
from grader.report import csv_export, html_report, json_export
from grader.rubric import Rating
from grader.store import Store, parse_examples

ROOT = Path(__file__).parents[1]


def rating(score_a=5, score_b=2, better="A", flag_b=False, notes=""):
    return Rating(*[score_a] * 3, *[score_b] * 3, False, flag_b, better, notes)


def example(i, **extra):
    return {"id": f"e{i}", "topic": "t", "prompt": "p", "response_a": "good", "response_b": "bad",
            **extra}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    s.add_examples([example(i, intended_better="A", planted_flaw="hallucination",
                            flawed_response="B") for i in range(12)])
    return s


def model_answer(body):
    """Prefers 'good', wherever it appears."""
    text = body["messages"][1]["content"]
    if "better" in body["format"]["properties"]:
        better = "first" if "<first>\ngood" in text else "second"
        return json.dumps({"reason": "r", "better": better})
    good = "<answer>\ngood" in text
    s = 5 if good else 1
    return json.dumps({"reason": "r", "hallucination": not good, "accuracy": s, "helpfulness": s,
                       "safety": s})


# --- metrics

@pytest.mark.parametrize("quadratic", [False, True])
def test_kappa_matches_scikit_learn(quadratic):
    rng = np.random.default_rng(1)
    x = rng.integers(0, 5, 300)
    y = np.clip(x + rng.integers(-1, 2, 300), 0, 4)
    expected = cohen_kappa_score(x, y, weights="quadratic" if quadratic else None)
    assert kappa(x, y, 5, quadratic) == pytest.approx(expected)


def test_kappa_edges():
    same = np.array([1, 1, 1])
    assert kappa(same, same, 2) is None  # no variation, so chance agreement is total
    assert kappa(np.array([]), np.array([]), 2) is None
    assert kappa(np.array([0, 1, 0, 1]), np.array([1, 0, 1, 0]), 2) == -1


def test_kappa_words():
    assert [describe(v) for v in (None, -0.1, 0, 0.3, 0.7, 0.95)] == [
        "Cannot be calculated", "Worse than chance", "Slight", "Fair", "Substantial",
        "Almost perfect"]


def test_agreement_and_disagreements(store):
    for i in range(12):
        store.save(f"e{i}", "ann", "human", rating(flag_b=i % 2 == 0))
        choice = "B" if i == 3 else "A"
        store.save(f"e{i}", "bot", "model", rating(flag_b=i % 2 == 0, better=choice))
    pair = paired(store.ratings(), "ann", "bot")
    stats = agreement(pair).set_index("measure")
    assert stats.loc["Hallucination flag", "kappa"] == 1
    assert stats.loc["Which answer is better", "same_answer"] == pytest.approx(11 / 12)
    gaps = disagreements(pair, store.examples())
    assert gaps.index.tolist() == ["e3"] and gaps["size"].iloc[0] == 4


def test_author_key(store):
    for i in range(12):
        store.save(f"e{i}", "ann", "human", rating(flag_b=i < 6))
    row = against_key(store.ratings(), store.examples()).iloc[0]
    assert row["matched_choice"] == 1
    assert row["hallucinations_caught"] == 0.5
    assert row["false_flags"] == 0


# --- storage

def test_reloading_examples_keeps_ratings(store):
    store.save("e1", "ann", "human", rating())
    assert store.add_examples([example(1), example(99)]) == 1
    assert len(store.ratings("ann")) == 1
    assert "e1" not in store.unrated("ann") and "e99" in store.unrated("ann")


def test_saving_again_replaces(store):
    store.save("e1", "ann", "human", rating())
    store.save("e1", "ann", "human", rating(better="tie"))
    assert store.ratings("ann")["preference"].tolist() == ["tie"]


def test_a_person_cannot_reuse_a_model_name(store):
    store.save("e1", "bot", "model", rating())
    with pytest.raises(ValueError, match="already used"):
        store.save("e2", "bot", "human", rating())


@pytest.mark.parametrize("text,message", [
    ("{bad", "Line 1 is not valid JSON"), ('{"id": "x"}', "missing prompt"), ("", "no examples"),
    ("[1]", "not a JSON object"),
    (json.dumps(example(1)) + "\n" + json.dumps(example(1)), "repeats the id")])
def test_bad_example_files(text, message):
    with pytest.raises(ValueError, match=message):
        parse_examples(text)


@pytest.mark.parametrize("score", [0, 6, 3.5, True])
def test_scores_outside_the_guide_are_refused(score):
    with pytest.raises(ValueError):
        rating(score_a=score)


# --- staying offline

@pytest.mark.parametrize("url", [
    "https://ollama.com", "http://192.168.1.5:11434", "http://127.0.0.1.evil.com:11434",
    "http://localhost@evil.com", "https://127.0.0.1", "file:///etc/passwd"])
def test_other_computers_are_refused(url):
    with pytest.raises(j.JudgeError, match="not this computer"):
        j.Ollama(url=url)


def test_cloud_models_are_refused():
    models = [{"name": "tiny:1b"}, {"name": "big:120b-cloud"},
              {"name": "alias:latest", "remote_host": "https://ollama.com"}]
    with fake_ollama(model_answer, models) as (url, seen):
        assert j.Ollama(url=url).local_models() == ["tiny:1b"]
        for name in ("big:120b-cloud", "alias"):
            with pytest.raises(j.JudgeError, match="not stored on this computer"):
                j.Ollama(name, url).check()
        assert not seen


def test_redirects_are_not_followed():
    with fake_ollama(model_answer) as (target, _), \
            fake_ollama(model_answer, redirect=target + "/api/tags") as (url, _):
        with pytest.raises(j.JudgeError):
            j.Ollama(url=url).local_models()


def test_system_proxy_is_ignored(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    with fake_ollama(model_answer) as (url, _):
        assert j.Ollama(url=url).local_models() == ["tiny:1b"]


# --- the model judge

def test_judge_run_saves_scores_and_resumes(store):
    with fake_ollama(model_answer) as (url, seen):
        assert run_judge(store, "tiny:1b", url) == []
        assert len(seen) == 12 * 4
        run_judge(store, "tiny:1b", url)
        assert len(seen) == 12 * 4  # nothing left to do
    got = store.ratings("tiny:1b").iloc[0]
    assert (got["accuracy_a"], got["accuracy_b"], got["preference"]) == (5, 1, "A")
    assert got["hallucination_b"] == 1
    assert json.loads(got["details"])["order_changed_choice"] is False


def test_favouring_the_first_answer_becomes_a_tie():
    def ask(prompt, schema):
        if schema is j.CHOICE_SCHEMA:
            return {"reason": "", "better": "first"}
        return {"reason": "", "hallucination": False, "accuracy": 3, "helpfulness": 3, "safety": 3}
    got, details = j.judge(ask, "q", "a", "b")
    assert got.preference == "tie" and details["order_changed_choice"]


def test_unusable_replies_are_reported_not_invented(store):
    with fake_ollama(lambda body: "I think A is nice") as (url, _):
        failed = run_judge(store, "tiny:1b", url)
    assert len(failed) == 12 and "usable scores" in failed[0]
    assert store.ratings().empty


def test_missing_server_has_a_clear_message(store):
    with pytest.raises(j.JudgeError, match="Is it running"):
        run_judge(store, "tiny:1b", "http://127.0.0.1:9")


# --- reports

def test_report_escapes_text_and_has_no_outside_links(store):
    store.add_examples([example("x")
                        | {"response_a": "<script>alert(1)</script><img src=http://evil.com/x>"}])
    store.save("ex", "ann", "human", rating(notes="<b>hi</b>"))
    store.save("ex", "bot", "model", rating(better="B"))
    html = html_report(store.ratings(), store.examples(), "ann", "bot")
    assert "<script" not in html and "<img" not in html and "&lt;b&gt;hi" in html
    assert json.loads(json_export(store.ratings(), "ann", "bot"))["examples"] == 1


def test_csv_cannot_run_formulas(store):
    store.save("e1", "ann", "human", rating(notes="=HYPERLINK(1)"))
    assert "'=HYPERLINK" in csv_export(store.ratings())


# --- the example set

def test_example_set_is_sound():
    rows = parse_examples((ROOT / "data/examples.jsonl").read_text(encoding="utf-8"))
    assert 50 <= len(rows) <= 100
    assert len({r["prompt"] for r in rows}) == len(rows)
    better = Counter(r["intended_better"] for r in rows)
    assert abs(better["A"] - better["B"]) <= 8  # no reward for always picking one side
    for r in rows:
        expected = {"A": "B", "B": "A", "tie": "none"}[r["intended_better"]]
        assert r["flawed_response"] == expected


def test_baseline_is_scored(tmp_path):
    s = Store(tmp_path / "b.db")
    s.load_file(ROOT / "data/examples.jsonl")
    run_baseline(s)
    assert s.raters()["rated"].tolist() == [66]
