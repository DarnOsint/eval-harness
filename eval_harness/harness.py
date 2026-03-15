"""
EvalHarness — the central orchestrator for running evaluation suites.

Usage:
    harness = EvalHarness(model_fn=my_model, pass_threshold=0.8)
    harness.add_eval(Eval(prompt="...", expected="..."))
    results = harness.run()
"""

from __future__ import annotations

import time
import traceback
from typing import Any, Callable, Optional

from .eval import Eval
from .graders import GRADER_REGISTRY, exact_match, get_grader
from .scorer import Scorer


class EvalHarness:
    """Orchestrates running one or more Evals against a model function.

    Args:
        model_fn: A callable(prompt: str) -> str. The function under test.
                  Can be overridden per-run by passing model_fn to run().
        default_grader: The grader to use when an Eval does not specify one.
                        Can be a string name or a callable. Defaults to
                        exact_match.
        pass_threshold: Score threshold for pass/fail. Default 1.0.
        verbose: If True, print per-eval progress to stdout.
    """

    def __init__(
        self,
        model_fn: Optional[Callable[[str], str]] = None,
        default_grader: Any = "exact_match",
        pass_threshold: float = 1.0,
        verbose: bool = False,
    ) -> None:
        self.model_fn = model_fn
        self.default_grader = default_grader
        self.pass_threshold = pass_threshold
        self.verbose = verbose
        self.scorer = Scorer(pass_threshold=pass_threshold)

        self._evals: list[Eval] = []
        self._results: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Eval management
    # ------------------------------------------------------------------

    def add_eval(self, eval_: Eval) -> None:
        """Add a single Eval to the suite.

        Args:
            eval_: An Eval instance.
        """
        self._evals.append(eval_)

    def add_evals(self, evals: list[Eval]) -> None:
        """Add multiple Evals to the suite.

        Args:
            evals: List of Eval instances.
        """
        self._evals.extend(evals)

    def clear_evals(self) -> None:
        """Remove all registered Evals."""
        self._evals.clear()

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def run(
        self,
        eval_suite: Optional[list[Eval]] = None,
        model_fn: Optional[Callable[[str], str]] = None,
        model_name: str = "unknown",
    ) -> list[dict[str, Any]]:
        """Run all evals (or an explicit suite) and return results.

        Results are also stored internally and accessible via get_results().

        Args:
            eval_suite: Optional list of Evals to run. If None, uses the
                        evals registered via add_eval().
            model_fn: Override the harness-level model_fn for this run.
            model_name: Human-readable name for the model (used in reports).

        Returns:
            List of result dicts, one per eval.
        """
        evals = eval_suite if eval_suite is not None else self._evals
        fn = model_fn or self.model_fn

        if fn is None:
            raise ValueError(
                "No model_fn provided. Pass one to EvalHarness() or to run()."
            )

        results: list[dict[str, Any]] = []
        for i, ev in enumerate(evals):
            if self.verbose:
                print(f"[{i + 1}/{len(evals)}] Running eval {ev.id} ...", end=" ")

            result = self.run_single(ev, fn, model_name=model_name)
            results.append(result)

            if self.verbose:
                status = "PASS" if result["passed"] else "FAIL"
                print(f"{status} (score={result['score']:.3f})")

        self._results = results
        return results

    def run_single(
        self,
        eval_: Eval,
        model_fn: Callable[[str], str],
        model_name: str = "unknown",
        extra_grader_kwargs: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run a single Eval and return its result dict.

        Args:
            eval_: The Eval to run.
            model_fn: The model callable.
            model_name: Human-readable model identifier.
            extra_grader_kwargs: Extra kwargs forwarded to the grader.

        Returns:
            Result dict with keys: eval_id, prompt, expected, output,
            score, passed, error, metadata, model, duration_s.
        """
        extra_grader_kwargs = extra_grader_kwargs or {}

        # Resolve grader
        grader_name = eval_.grader or self.default_grader
        if callable(grader_name):
            grader_fn = grader_name
        elif isinstance(grader_name, str):
            grader_fn = get_grader(grader_name)
        else:
            grader_fn = exact_match

        output: str = ""
        score: float = 0.0
        error: Optional[str] = None
        start = time.perf_counter()

        try:
            output = model_fn(eval_.prompt)
        except Exception:
            error = traceback.format_exc()

        duration = time.perf_counter() - start

        if error is None:
            try:
                score = float(
                    grader_fn(output, eval_.expected, **extra_grader_kwargs)
                )
                score = max(0.0, min(1.0, score))
            except Exception:
                error = traceback.format_exc()
                score = 0.0

        result: dict[str, Any] = {
            "eval_id": eval_.id,
            "prompt": eval_.prompt,
            "expected": eval_.expected,
            "output": output,
            "score": score,
            "passed": score >= self.pass_threshold,
            "error": error,
            "metadata": eval_.metadata,
            "model": model_name,
            "duration_s": round(duration, 4),
        }

        return result

    # ------------------------------------------------------------------
    # Results access
    # ------------------------------------------------------------------

    def get_results(self) -> list[dict[str, Any]]:
        """Return results from the most recent run() call.

        Returns:
            List of result dicts. Empty if run() has not been called.
        """
        return list(self._results)

    def get_evals(self) -> list[Eval]:
        """Return a copy of the registered eval list."""
        return list(self._evals)

    # ------------------------------------------------------------------
    # Multi-model comparison
    # ------------------------------------------------------------------

    def compare_models(
        self,
        model_fns: dict[str, Callable[[str], str]],
        eval_suite: Optional[list[Eval]] = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Run the same eval suite against multiple models.

        Args:
            model_fns: Dict mapping model_name -> callable.
            eval_suite: Optional list of Evals. Falls back to registered evals.

        Returns:
            Dict mapping model_name -> list of result dicts.
        """
        all_results: dict[str, list[dict[str, Any]]] = {}
        for name, fn in model_fns.items():
            all_results[name] = self.run(
                eval_suite=eval_suite, model_fn=fn, model_name=name
            )
        return all_results
