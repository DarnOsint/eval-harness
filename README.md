## 💖 Support This Project — Donations Keep It Free!

Built for the developer and AI agent community. If this saved you hours of work, please consider donating:

- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`

Every contribution keeps this project free and actively maintained. Thank you! 🙏

---

# eval-harness

A lightweight, extensible Python test harness for evaluating LLM outputs — run evals, score responses, compare models, and track regressions.

```
pip install pydantic numpy
```

---

## Features

- **EvalHarness** — run any eval suite against any callable model function
- **Graders** — exact match, substring contains, regex, token F1, and LLM-as-judge
- **Scorer** — per-eval scoring, pass/fail thresholds, aggregate stats, per-tag breakdowns
- **EvalReporter** — Markdown and JSON reports, regression detection between runs
- **EvalDataset** — load from JSON/CSV, filter by tag, random sample, save back to disk
- Zero external API dependencies — works fully offline with your own model callables
- Clean Pydantic v2 data models throughout

---

## Quick Start

```python
from eval_harness import Eval, EvalHarness, EvalReporter, Scorer

# 1. Define a model function (replace with your real LLM call)
def my_model(prompt: str) -> str:
    return "Paris"  # stub

# 2. Define evals
evals = [
    Eval(prompt="What is the capital of France?", expected="Paris", grader="exact_match"),
    Eval(prompt="Name the largest planet.", expected="Jupiter", grader="contains"),
]

# 3. Run
harness = EvalHarness(model_fn=my_model, pass_threshold=1.0, verbose=True)
results = harness.run(eval_suite=evals, model_name="my-model-v1")

# 4. Score
scorer = Scorer()
print(scorer.aggregate(results))

# 5. Report
reporter = EvalReporter()
print(reporter.to_markdown(results))
```

---

## Project Layout

```
eval-harness/
├── eval_harness/
│   ├── __init__.py       # Public API exports
│   ├── eval.py           # Eval dataclass — prompt, expected, grader, metadata
│   ├── graders.py        # Grading functions + GRADER_REGISTRY
│   ├── harness.py        # EvalHarness — run(), run_single(), compare_models()
│   ├── scorer.py         # Scorer — aggregate(), pass_rate(), mean_score()
│   ├── reporter.py       # EvalReporter — Markdown, JSON, regression reports
│   └── dataset.py        # EvalDataset — load, sample, filter, save
├── examples/
│   ├── run_evals.py          # Core workflow demo
│   └── regression_check.py  # Regression detection demo
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Modules

### `eval_harness.eval` — `Eval`

A single evaluation unit.

| Field | Type | Description |
|---|---|---|
| `id` | `str` | Auto-generated UUID |
| `prompt` | `str` | Input sent to the model |
| `expected` | `Any` | Reference answer |
| `grader` | `str \| None` | Grader name from registry |
| `metadata` | `dict` | Tags, category, difficulty, etc. |

```python
from eval_harness import Eval

# Inline
ev = Eval(prompt="2+2?", expected="4", grader="exact_match",
          metadata={"category": "math"})

# From JSON file
evals = Eval.load_from_json("my_evals.json")

# From CSV file (columns: prompt, expected, grader, id, + any metadata columns)
evals = Eval.load_from_csv("my_evals.csv")
```

---

### `eval_harness.graders` — Built-in Graders

All graders return a `float` in `[0.0, 1.0]`.

| Name | Function | Description |
|---|---|---|
| `exact_match` | `exact_match(output, expected)` | 1.0 if strings match after strip |
| `contains` | `contains(output, expected)` | 1.0 if expected is a substring of output |
| `regex_match` | `regex_match(output, pattern)` | 1.0 if pattern matches anywhere in output |
| `f1_score` | `f1_score(output, expected)` | Token-level F1 (SQuAD-style) |
| `llm_grader` | `llm_grader(output, expected, criteria, model_fn)` | LLM-as-judge scoring |

```python
from eval_harness.graders import exact_match, contains, regex_match, f1_score

exact_match("Paris", "Paris")          # 1.0
contains("The answer is 42", "42")     # 1.0
regex_match("2024-01-15", r"\d{4}-\d{2}-\d{2}")  # 1.0
f1_score("the cat sat", "the cat")     # 0.857
```

Register a custom grader:

```python
from eval_harness.graders import GRADER_REGISTRY

def my_grader(output, expected, **kwargs):
    return 1.0 if output.lower() == expected.lower() else 0.0

GRADER_REGISTRY["case_insensitive"] = my_grader
```

---

### `eval_harness.harness` — `EvalHarness`

```python
harness = EvalHarness(
    model_fn=my_model,        # callable(prompt: str) -> str
    default_grader="exact_match",
    pass_threshold=0.8,       # score >= 0.8 counts as pass
    verbose=True,
)

# Run a suite
results = harness.run(eval_suite=evals, model_name="gpt-4o")

# Run a single eval
result = harness.run_single(ev, model_fn=my_model)

# Compare multiple models
comparison = harness.compare_models(
    model_fns={"gpt-4o": gpt4o_fn, "claude-3": claude_fn},
    eval_suite=evals,
)

# Retrieve last run results
results = harness.get_results()
```

---

### `eval_harness.scorer` — `Scorer`

```python
scorer = Scorer(pass_threshold=1.0)

# Single result
result = scorer.score(result_dict)  # adds/updates result["passed"]

# Aggregates
stats = scorer.aggregate(results)
# {total, passed, failed, errors, pass_rate, mean_score,
#  median_score, min_score, max_score, std_score, mean_duration_s}

pass_rate = scorer.pass_rate(results)   # float
mean      = scorer.mean_score(results)  # float

# Breakdown by metadata tag
by_cat = scorer.breakdown_by_tag(results, tag_key="category")
```

---

### `eval_harness.reporter` — `EvalReporter`

```python
reporter = EvalReporter()

# High-level summary
summary = reporter.summary(results)

# Markdown report (string or file)
md_str = reporter.to_markdown(results, title="My Eval Run")
reporter.save_markdown(results, "report.md")

# JSON export (string or file)
json_str = reporter.to_json(results)
reporter.save_json(results, "report.json")

# Regression detection
check = reporter.regression_check(baseline_results, current_results, tolerance=0.01)
# {regressions, improvements, unchanged, has_regressions,
#  baseline_pass_rate, current_pass_rate, delta_pass_rate}

# Regression Markdown report
md = reporter.regression_markdown(baseline_results, current_results)
```

---

### `eval_harness.dataset` — `EvalDataset`

```python
from eval_harness import EvalDataset

# Load from file
ds = EvalDataset.load("evals.json")
ds = EvalDataset.load("evals.csv")

# Add evals
ds.add(Eval(prompt="...", expected="..."))

# Filter
science = ds.filter_by_tag("science", tag_key="category")
hard    = ds.filter_by_metadata(difficulty="hard")

# Sample
sample = ds.sample(n=50, seed=42)

# Merge two datasets
combined = ds.merge(other_ds)

# Save
ds.save("evals.json")
ds.save("evals.csv")

# Iterate
for ev in ds:
    print(ev.prompt)
```

---

## Dataset File Formats

**JSON** — array of eval objects:

```json
[
  {
    "id": "abc-123",
    "prompt": "What is 2+2?",
    "expected": "4",
    "grader": "exact_match",
    "metadata": {"category": "math"}
  }
]
```

**CSV** — header row with `prompt` and `expected` required:

```
id,prompt,expected,grader,category,difficulty
,What is 2+2?,4,exact_match,math,easy
,Capital of France?,Paris,exact_match,geography,easy
```

---

## Running the Examples

```bash
# Core eval workflow
python examples/run_evals.py

# Regression detection between model versions
python examples/regression_check.py
```

Both scripts write output files to `examples/_output/` (excluded from git).

---

## Result Dict Schema

Every result returned by `EvalHarness.run()` and `run_single()` has this shape:

```python
{
    "eval_id":    str,    # from Eval.id
    "prompt":     str,
    "expected":   Any,
    "output":     str,    # raw model output
    "score":      float,  # 0.0 – 1.0
    "passed":     bool,   # score >= pass_threshold
    "error":      str | None,  # traceback if model or grader raised
    "metadata":   dict,
    "model":      str,    # model_name passed to run()
    "duration_s": float,  # wall-clock seconds for model call
}
```

---

## License

MIT License — Copyright (c) 2025 DarnOsint. See [LICENSE](LICENSE).
