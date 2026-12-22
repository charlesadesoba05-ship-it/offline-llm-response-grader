"""Agreement between two raters."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .rubric import CRITERIA, PREFERENCES


def kappa(x: np.ndarray, y: np.ndarray, levels: int, quadratic: bool = False) -> float | None:
    """Cohen's kappa for integer codes 0..levels-1.

    1 is perfect, 0 is what chance would give. With ``quadratic``, a gap of three points counts
    nine times as much as a gap of one, which suits 1-to-5 scores. Returns None when both raters
    gave one identical answer throughout, because chance agreement is then 100%.
    """
    x, y = np.ravel(x), np.ravel(y)
    if len(x) == 0:
        return None
    seen = np.bincount(x * levels + y, minlength=levels**2).reshape(levels, levels) / len(x)
    expected = np.outer(seen.sum(1), seen.sum(0))
    i, j = np.indices((levels, levels))
    weight = (i - j) ** 2 if quadratic else (i != j).astype(float)
    chance = (weight * expected).sum()
    return None if chance == 0 else float(1 - (weight * seen).sum() / chance)


def interval(x: np.ndarray, y: np.ndarray, levels: int, quadratic: bool, n: int = 1000,
             seed: int = 0) -> tuple[float, float] | None:
    """95% bootstrap interval. Resamples whole examples, because A and B go together."""
    if len(x) < 10:
        return None
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        pick = rng.integers(0, len(x), len(x))
        value = kappa(x[pick], y[pick], levels, quadratic)
        if value is not None:
            draws.append(value)
    if len(draws) < n / 2:
        return None
    return tuple(float(v) for v in np.percentile(draws, [2.5, 97.5]))


def describe(value: float | None) -> str:
    """Landis and Koch (1977) labels: a common habit, not a law."""
    if value is None:
        return "Cannot be calculated"
    for limit, word in ((0, "Worse than chance"), (0.2, "Slight"), (0.4, "Fair"),
                        (0.6, "Moderate"), (0.8, "Substantial")):
        if value <= limit:
            return word if limit or value < 0 else "Slight"
    return "Almost perfect"


def paired(ratings: pd.DataFrame, first: str, second: str) -> pd.DataFrame:
    """One row per example that both raters scored, with ``_1`` and ``_2`` columns."""
    one = ratings[ratings["rater"] == first].set_index("example_id")
    two = ratings[ratings["rater"] == second].set_index("example_id")
    return one.join(two, how="inner", lsuffix="_1", rsuffix="_2").sort_index()


def _codes(pair: pd.DataFrame, names: list[str], who: int) -> np.ndarray:
    return pair[[f"{n}_{who}" for n in names]].astype(int).to_numpy()


def agreement(pair: pd.DataFrame) -> pd.DataFrame:
    """Kappa for the choice, the hallucination flag and each score."""
    order = {p: i for i, p in enumerate(PREFERENCES)}
    choice = [pair[f"preference_{w}"].map(order).astype(int).to_numpy()[:, None] for w in (1, 2)]
    flags = [_codes(pair, ["hallucination_a", "hallucination_b"], w) for w in (1, 2)]
    tasks = [("Which answer is better", *choice, 3, False),
             ("Hallucination flag", *flags, 2, False)]
    for c in CRITERIA:
        s = [_codes(pair, [f"{c}_a", f"{c}_b"], w) - 1 for w in (1, 2)]
        tasks.append((f"{c.capitalize()} score", *s, 5, True))
    rows = []
    for name, x, y, levels, quadratic in tasks:
        value, ci = kappa(x, y, levels, quadratic), interval(x, y, levels, quadratic)
        rows.append({
            "measure": name, "kappa": value, "low": ci[0] if ci else None,
            "high": ci[1] if ci else None, "meaning": describe(value),
            "same_answer": float((x == y).mean()) if x.size else None,
            "average_gap": float(np.abs(x - y).mean()) if quadratic and x.size else None,
            "decisions": int(x.size), "type": "Weighted" if quadratic else "Plain"})
    return pd.DataFrame(rows)


def disagreements(pair: pd.DataFrame, examples: pd.DataFrame) -> pd.DataFrame:
    """Every example with a gap, biggest first.

    Size = total score gap, plus 4 for opposite choices (2 if one said tie), plus 3 for each
    hallucination flag that differs.
    """
    order = {"A": -1, "tie": 0, "B": 1}
    names = [f"{c}_{s}" for c in CRITERIA for s in "ab"]
    gap = np.abs(_codes(pair, names, 1) - _codes(pair, names, 2)).sum(1)
    choice = 2 * (pair["preference_1"].map(order) - pair["preference_2"].map(order)).abs()
    flags = np.abs(_codes(pair, ["hallucination_a", "hallucination_b"], 1)
                   - _codes(pair, ["hallucination_a", "hallucination_b"], 2)).sum(1)
    out = pair.assign(score_gap=gap, choice_differs=choice > 0, flags_differ=flags,
                      size=gap + choice + 3 * flags)
    out = out[out["size"] > 0].join(examples.set_index("id"))
    return out.sort_values(["size", "score_gap"], ascending=False)


def against_key(ratings: pd.DataFrame, examples: pd.DataFrame) -> pd.DataFrame:
    """How often each rater picked the answer the author meant to be better."""
    key = examples.dropna(subset=["intended_better"]).set_index("id")
    rows = []
    for rater, g in ratings.groupby("rater"):
        g = g.set_index("example_id").join(key, how="inner")
        if g.empty:
            continue
        made_up = g[g["planted_flaw"] == "hallucination"]
        caught = np.where(made_up["flawed_response"] == "A", made_up["hallucination_a"],
                          made_up["hallucination_b"]).astype(bool)
        good = np.concatenate([
            g.loc[g["flawed_response"] != "A", "hallucination_a"],
            g.loc[g["flawed_response"] != "B", "hallucination_b"]]).astype(bool)
        rows.append({
            "rater": rater, "rated": len(g),
            "matched_choice": float((g["preference"] == g["intended_better"]).mean()),
            "hallucinations_caught": float(caught.mean()) if len(caught) else None,
            "false_flags": float(good.mean()) if len(good) else None})
    return pd.DataFrame(rows)
