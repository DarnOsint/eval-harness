"""
examples/run_evals.py

Demonstrates the core eval-harness workflow:
  1. Define evals inline and via a dataset file
  2. Run them against one or more model functions
  3. Score, report, and save results

Run with:
    python examples/run_evals.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Allow running from the repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from eval_harness import (
    Eval,
    EvalDataset,
    EvalHarness,
    EvalReporter,
    Scorer,
    exact_match,
    contains,
)


# ---------------------------------------------------------------------------
# 1. Define simple model stubs (replace with real API calls in production)
# ---------------------------------------------------------------------------

def model_v1(prompt: str) -> str:
    """Simulated model v1 — returns deterministic answers for demo evals."""
    answers = {
        "What is the capital of France?": "Paris",
        "What is 2 + 2?": "4",
        "Name the largest planet in the solar system.": "Jupiter",
        "What language is CPython written in?": "C and Python",
        "Who wrote Hamlet?": "William Shakespeare",
        "What is the boiling point of water in Celsius?": "100",
    }
    return answers.get(prompt, "I don't know.")


def model_v2(prompt: str) -> str:
    """Simulated model v2 — slightly different answers to demo comparison."""
    answers = {
        "What is the capital of France?": "Paris",
        "What is 2 + 2?": "The answer is 4",       # contains match, not exact
        "Name the largest planet in the solar system.": "Jupiter",
        "What language is CPython written in?": "Python",  # partial
        "Who wrote Hamlet?": "Shakespeare",                # partial
        "What is the boiling point of water in Celsius?": "100 degrees Celsius",
    }
    return answers.get(prompt, "Unknown.")


# ---------------------------------------------------------------------------
# 2. Build a dataset of evals
# ---------------------------------------------------------------------------

evals = [
    Eval(
        prompt="What is the capital of France?",
        expected="Paris",
        grader="exact_match",
        metadata={"category": "geography", "difficulty": "easy"},
    ),
    Eval(
        prompt="What is 2 + 2?",
        expected="4",
        grader="exact_match",
        metadata={"category": "math", "difficulty": "easy"},
    ),
    Eval(
        prompt="Name the largest planet in the solar system.",
        expected="Jupiter",
        grader="contains",
        metadata={"category": "science", "difficulty": "easy"},
    ),
    Eval(
        prompt="What language is CPython written in?",
        expected="C",
        grader="contains",
        metadata={"category": "programming", "difficulty": "medium"},
    ),
    Eval(
        prompt="Who wrote Hamlet?",
        expected="Shakespeare",
        grader="contains",
        metadata={"category": "literature", "difficulty": "easy"},
    ),
    Eval(
        prompt="What is the boiling point of water in Celsius?",
        expected=r"^100",
        grader="regex_match",
        metadata={"category": "science", "difficulty": "easy"},
    ),
]

dataset = EvalDataset(evals=evals, name="demo-trivia")
print(f"Dataset: {dataset}")
print(f"  Total evals: {len(dataset)}")

# Filter by category
science_evals = dataset.filter_by_tag("science", tag_key="category")
print(f"  Science evals: {len(science_evals)}")

# Sample
sample = dataset.sample(n=3, seed=42)
print(f"  Sample of 3: {[e.id[:8] for e in sample]}")
print()


# ---------------------------------------------------------------------------
# 3. Save and reload the dataset (round-trip demo)
# ---------------------------------------------------------------------------

output_dir = Path(__file__).parent / "_output"
output_dir.mkdir(exist_ok=True)

json_path = output_dir / "demo-trivia.json"
dataset.save(json_path)
print(f"Dataset saved to: {json_path}")

reloaded = EvalDataset.load(json_path, name="demo-trivia-reloaded")
print(f"Reloaded dataset: {reloaded} (evals: {len(reloaded)})")
print()


# ---------------------------------------------------------------------------
# 4. Run evals — single model
# ---------------------------------------------------------------------------

harness = EvalHarness(
    model_fn=model_v1,
    default_grader="exact_match",
    pass_threshold=1.0,
    verbose=True,
)

print("=== Running with model_v1 ===")
results_v1 = harness.run(eval_suite=list(dataset), model_name="model_v1")
print()


# ---------------------------------------------------------------------------
# 5. Score and aggregate
# ---------------------------------------------------------------------------

scorer = Scorer(pass_threshold=1.0)
agg = scorer.aggregate(results_v1)
print("Aggregate stats (model_v1):")
for k, v in agg.items():
    print(f"  {k}: {v}")
print()

breakdown = scorer.breakdown_by_tag(results_v1, tag_key="category")
print("Breakdown by category:")
for cat, stats in breakdown.items():
    print(f"  {cat}: pass_rate={stats['pass_rate']:.1%} mean={stats['mean_score']:.3f}")
print()


# ---------------------------------------------------------------------------
# 6. Compare two models
# ---------------------------------------------------------------------------

print("=== Comparing model_v1 vs model_v2 ===")
comparison = harness.compare_models(
    model_fns={"model_v1": model_v1, "model_v2": model_v2},
    eval_suite=list(dataset),
)

for model_name, results in comparison.items():
    pr = scorer.pass_rate(results)
    ms = scorer.mean_score(results)
    print(f"  {model_name}: pass_rate={pr:.1%}  mean_score={ms:.3f}")
print()


# ---------------------------------------------------------------------------
# 7. Generate report
# ---------------------------------------------------------------------------

reporter = EvalReporter(scorer=scorer)

# Markdown report
md = reporter.to_markdown(results_v1, title="Demo Eval Run — model_v1")
md_path = output_dir / "report_v1.md"
reporter.save_markdown(results_v1, md_path, title="Demo Eval Run — model_v1")
print(f"Markdown report saved to: {md_path}")

# JSON export
json_report_path = output_dir / "report_v1.json"
reporter.save_json(results_v1, json_report_path)
print(f"JSON report saved to: {json_report_path}")

# Print summary section of the markdown
print()
print(md[:800])
