# Offline LLM response grader

Score pairs of AI answers for accuracy, helpfulness and safety. Have a small local model score the
same pairs. Then see how far you agree, and exactly where you do not.

Nothing leaves your laptop, so it suits sensitive text such as medical content.

![The Compare tab, shown with simulated scores](docs/compare.png)

*The scores in this screenshot are simulated to show the layout. They are not results from a real
person or model.*

## What it does

- **Side-by-side scoring** on a 1-to-5 guide, plus a hallucination flag and an overall choice. The
  model's scores stay hidden while you work.
- **A local model as second rater**, through [Ollama](https://ollama.com).
- **Agreement measured properly:** Cohen's kappa with 95% intervals, for the choice, the flag and each
  score.
- **A list of disagreements**, biggest first, with both answers and both sets of notes.
- **Export** to one HTML report, CSV or JSON.
- **66 original examples** with planted flaws and an answer key. See [data/README.md](data/README.md).

## Set it up

You need Python 3.10 or newer and [Ollama](https://ollama.com/download). Go online once for this part:

```bash
git clone https://github.com/YOUR-USERNAME/offline-llm-response-grader
cd offline-llm-response-grader
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e .
ollama pull llama3.2:3b                              # about 2 GB
```

You can now disconnect from the internet.

```bash
streamlit run app.py
```

1. **Score:** enter your name and work through the examples.
2. **Run the local model:** pick the model and start it. You can stop and carry on later.
3. **Compare:** read the agreement, look at the disagreements and export the report.

Any Ollama model you have downloaded will show up in the list. Small models are fast and make more
mistakes, which is part of what this tool helps you see.

For long runs, use the command line:

```bash
grader judge --model llama3.2:3b
grader report "Your name" llama3.2:3b
```

## How it stays offline

- Only addresses on your own computer are accepted. Proxies and redirects are ignored.
- **Cloud models are refused.** Ollama can send requests to its own cloud models through the same local
  address, so a local address alone is not enough. This tool only uses models stored on your
  computer. To switch the cloud off in Ollama as well, set `OLLAMA_NO_CLOUD=1`
  ([Ollama FAQ](https://docs.ollama.com/faq)).
- Streamlit's usage statistics are turned off, and only your computer can open the page.
- Scores are kept in one SQLite file, `data/grader.db`, which Git ignores.

Tests cover the address, proxy, redirect and cloud model rules. The file is not encrypted, so turn on
disk encryption if the text is sensitive. An exported report contains the full text too.

## How the model scores

Each example takes four short questions:

1. Score answer A alone.
2. Score answer B alone.
3. Choose the better one, with A first.
4. Choose again, with B first.

Models often favour the answer they read first. If swapping the order changes the winner, the tool
records a tie. If a reply cannot be used, the example is reported as failed and no score is made up.

## Reading the results

- **Kappa** is agreement beyond chance. 1 is perfect and 0 is what guessing would give. Two raters who
  both nearly always say "safe" can agree 95% of the time and still have a low kappa.
- The 1-to-5 scores use **quadratic weights**, so 5 against 1 counts far more than 5 against 4.
- **Compare with the length baseline.** It always prefers the longer answer and matches the author's
  key 68% of the time. A model that does no better has not shown any judgement.
- Agreement is not the same as being right. You and the model can share a mistake.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use a stand-in for Ollama, so they need no model and no internet. Kappa is checked against
scikit-learn.

## Layout

```
app.py                 Streamlit app
src/grader/rubric.py   Scoring guide, shared by people and models
src/grader/judge.py    Local model rater and offline safeguards
src/grader/metrics.py  Kappa, intervals, disagreements
src/grader/store.py    SQLite storage
src/grader/report.py   HTML, CSV and JSON export
data/examples.jsonl    66 original examples
docs/RUBRIC.md         Full scoring guide
```

## Licence

[MIT](LICENSE)
