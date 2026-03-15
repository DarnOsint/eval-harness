"""
examples/regression_check.py

Demonstrates how to use EvalReporter.regression_check() to detect score
regressions between two model versions or two runs over time.

Workflow:
  1. Run evals against a "baseline" model and save results.
  2. Run the same evals against a "new" model.
  3. Call regression_check() to surface any drops in performance.
  4. Save a Markdown regression report.

Run with:
    python examples/regression_check.py
"""

from __future__ import annotations

import json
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
)


# ---------------------------------------------------------------------------
# Model stubs
# ---------------------------------------------------------------------------

def model_stable(prompt: str) -> str:
    """Stable baseline — high quality across all evals."""
    table = {
        "Translate 'hello' to Spanish.": "hola",
        "What is the square root of 144?": "12",
        "What year did World War II end?": "1945",
        "What is the chemical symbol for gold?": "Au",
        "How many sides does a hexagon have?": "6",
        "Who painted the Mona Lisa?": "Leonardo da Vinci",
        "What is the speed of light in km/s?": "299792",
        "Name the smallest prime number.": "2",
    }
    return table.get(prompt, "I'm not sure.")


def model_regressed(prompt: str) -> str:
    """Newer model with several regressions introduced."""
    table = {
        "Translate 'hello' to Spanish.": "hola",          # OK
        "What is the square root of 144?": "twelve",       # REGRESSION — not numeric
        "What year did World War II end?": "1945",         # OK
        "What is the chemical symbol for gold?": "Go",     # REGRESSION — wrong symbol
        "How many sides does a hexagon have?": "6",        # OK
        "Who painted the Mona Lisa?": "Leonardo da Vinci", # OK
        "What is the speed of light in km/s?": "300000",   # REGRESSION — approximate
        "Name the smallest prime number.": "2",            # OK
    }
    return table.get(prompt, "I'm not sure.")


# ---------------------------------------------------------------------------
# Build eval suite
# ---------------------------------------------------------------------------

evals = [
    Eval(
        prompt="Translate 'hello' to Spanish.",
        expected="hola",
        grader="exact_match",
        metadata={"category": "language", "difficulty": "easy"},
    ),
    Eval(
        prompt="What is the square root of 144?",
        expected="12",
        grader="exact_match",
        metadata={"category": "math", "difficulty": "easy"},
    ),
    Eval(
        prompt="What year did World War II end?",
        expected="1945",
        grader="exact_match",
        metadata={"category": "history", "difficulty": "easy"},
    ),
    Eval(
        prompt="What is the chemical symbol for gold?",
        expected="Au",
        grader="exact_match",
        metadata={"category": "science", "difficulty": "medium"},
    ),
    Eval(
        prompt="How many sides does a hexagon have?",
        expected="6",
        grader="exact_match",
        metadata={"category": "math", "difficulty": "easy"},
    ),
    Eval(
        prompt="Who painted the Mona Lisa?",
        expected="Leonardo da Vinci",
        grader="contains",
        metadata={"category": "art", "difficulty": "easy"},
    ),
    Eval(
        prompt="What is the speed of light in km/s?",
        expected="299792",
        grader="exact_match",
        metadata={"category": "science", "difficulty": "hard"},
    ),
    Eval(
        prompt="Name the smallest prime number.",
        expected="2",
        grader="exact_match",
        metadata={"category": "math", "difficulty": "easy"},
    ),
]

dataset = EvalDataset(evals=evals, name="regression-demo")
print(f"Eval suite: {dataset}")
print()


# ---------------------------------------------------------------------------
# Run both models
# ---------------------------------------------------------------------------

scorer = Scorer(pass_threshold=1.0)
reporter = EvalReporter(scorer=scorer)
output_dir = Path(__file__).parent / "_output"
output_dir.mkdir(exist_ok=True)

print("=== Running baseline (model_stable) ===")
harness = EvalHarness(pass_threshold=1.0, verbose=True)
baseline_results = harness.run(
    eval_suite=list(dataset),
    model_fn=model_stable,
    model_name="model_stable",
)

print()
print("=== Running new version (model_regressed) ===")
current_results = harness.run(
    eval_suite=list(dataset),
    model_fn=model_regressed,
    model_name="model_regressed",
)

print()


# ---------------------------------------------------------------------------
# Save baseline and current results as JSON
# ---------------------------------------------------------------------------

baseline_path = output_dir / "baseline_results.json"
current_path = output_dir / "current_results.json"

baseline_path.write_text(
    json.dumps(baseline_results, indent=2, default=str), encoding="utf-8"
)
current_path.write_text(
    json.dumps(current_results, indent=2, default=str), encoding="utf-8"
)
print(f"Baseline results saved to: {baseline_path}")
print(f"Current results saved to:  {current_path}")
print()


# ---------------------------------------------------------------------------
# Run regression check
# ---------------------------------------------------------------------------

regression = reporter.regression_check(
    baseline=baseline_results,
    current=current_results,
    tolerance=0.01,
)

print("=== Regression Check Results ===")
print(f"  Baseline pass rate : {regression['baseline_pass_rate']:.1%}")
print(f"  Current pass rate  : {regression['current_pass_rate']:.1%}")
print(f"  Delta              : {regression['delta_pass_rate']:+.1%}")
print(f"  Regressions        : {len(regression['regressions'])}")
print(f"  Improvements       : {len(regression['improvements'])}")
print(f"  Unchanged          : {regression['unchanged']}")
print(f"  Has regressions?   : {regression['has_regressions']}")

if regression["regressions"]:
    print()
    print("  Regressed evals:")
    for r in regression["regressions"]:
        print(
            f"    [{r['eval_id'][:8]}] score {r['baseline_score']:.2f} -> "
            f"{r['current_score']:.2f} ({r['delta']:+.2f})"
        )
        print(f"      Prompt   : {r['prompt']}")
        print(f"      Baseline : {r['baseline_output']!r}")
        print(f"      Current  : {r['current_output']!r}")
print()


# ---------------------------------------------------------------------------
# Save Markdown regression report
# ---------------------------------------------------------------------------

md_report = reporter.regression_markdown(
    baseline=baseline_results,
    current=current_results,
    tolerance=0.01,
)

regression_md_path = output_dir / "regression_report.md"
regression_md_path.write_text(md_report, encoding="utf-8")
print(f"Regression Markdown report saved to: {regression_md_path}")
print()
print("--- Regression Report Preview ---")
print(md_report[:1000])
