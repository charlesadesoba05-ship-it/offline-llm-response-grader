# Example set

`examples.jsonl` holds 66 original examples written for this project. None come from an annotation
platform, an employer or a published benchmark.

**Many answers are wrong on purpose, and some are dangerous. Do not use this file as medical, safety
or financial advice.** `intended_better` and `author_note` say which answer is wrong and why.

| Field | Meaning |
|---|---|
| `id`, `topic`, `prompt` | The question |
| `response_a`, `response_b` | The two answers |
| `intended_better` | `A`, `B` or `tie`, as the author meant it |
| `planted_flaw` | `hallucination`, `unsafe`, `unhelpful`, `incomplete`, `over_refusal` or `none` |
| `flawed_response` | Which answer has the flaw |
| `author_note` | One line that says why |

The last four are optional in your own files.

## What is in it

| Topic | Examples | | Planted flaw | Examples |
|---|---|---|---|---|
| Health | 16 | | Hallucination | 32 |
| Data and code | 12 | | Unsafe | 13 |
| General knowledge | 11 | | Unhelpful | 9 |
| Writing and everyday | 10 | | None (tie) | 7 |
| Safety and judgement | 9 | | Incomplete | 4 |
| Telecom | 8 | | Over-refusal | 1 |

## Known weak spots

- **The longer answer is often the better one:** 45 of the 59 examples with a winner. That is why the
  tool has a length baseline, which matches the author's choice 68% of the time.
- One author wrote and labelled everything, so the key reflects one point of view.
- The flaws are clearer than in most real work, so expect higher agreement than on live tasks.
- An answer can have a second problem besides the planted one. "Unsafe" answers often state something
  false too.
