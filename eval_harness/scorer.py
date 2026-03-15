"""
Scorer — computes scores for individual results and aggregates across suites.

A "result" is a dict produced by EvalHarness.run_single() with the shape:

    {
        "eval_id":   str,
        "prompt":    str,
        "expected":  Any,
        "output":    str,
        "score":     float,   # in [0.0, 1.0]
        "passed":    bool,
        "error":     str | None,
        "metadata":  dict,
        "model":     str,
        "duration_s": float,
    }
"""

from __future__ import annotations

import math
from typing import Any


class Scorer:
    """Computes and aggregates scores for eval results.

    Args:
        pass_threshold: A score >= this value is considered a pass.
                        Defaults to 1.0 (exact match / perfect score).
    """

    def __init__(self, pass_threshold: float = 1.0) -> None:
        if not (0.0 <= pass_threshold <= 1.0):
            raise ValueError("pass_threshold must be in [0.0, 1.0]")
        self.pass_threshold = pass_threshold

    # ------------------------------------------------------------------
    # Single result scoring
    # ------------------------------------------------------------------

    def score(self, result: dict[str, Any]) -> dict[str, Any]:
        """Enrich a result dict with pass/fail based on the pass threshold.

        The result dict is expected to already contain a ``score`` key set
        by the grader. This method adds / overwrites the ``passed`` key.

        Args:
            result: A result dict from EvalHarness.run_single().

        Returns:
            The same result dict with ``passed`` set correctly.
        """
        raw_score = float(result.get("score", 0.0))
        result["passed"] = raw_score >= self.pass_threshold
        return result

    # ------------------------------------------------------------------
    # Aggregate helpers
    # ------------------------------------------------------------------

    def aggregate(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute a full aggregate statistics dict over a list of results.

        Args:
            results: List of result dicts (already scored).

        Returns:
            Dict with keys:
                total, passed, failed, errors,
                pass_rate, mean_score, median_score,
                min_score, max_score, std_score,
                mean_duration_s
        """
        if not results:
            return {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "errors": 0,
                "pass_rate": 0.0,
                "mean_score": 0.0,
                "median_score": 0.0,
                "min_score": 0.0,
                "max_score": 0.0,
                "std_score": 0.0,
                "mean_duration_s": 0.0,
            }

        scores = [float(r.get("score", 0.0)) for r in results]
        passed = sum(1 for r in results if r.get("passed", False))
        errors = sum(1 for r in results if r.get("error") is not None)
        durations = [float(r.get("duration_s", 0.0)) for r in results]

        mean = sum(scores) / len(scores)
        variance = sum((s - mean) ** 2 for s in scores) / len(scores)

        sorted_scores = sorted(scores)
        n = len(sorted_scores)
        if n % 2 == 1:
            median = sorted_scores[n // 2]
        else:
            median = (sorted_scores[n // 2 - 1] + sorted_scores[n // 2]) / 2.0

        return {
            "total": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "errors": errors,
            "pass_rate": round(passed / len(results), 4),
            "mean_score": round(mean, 4),
            "median_score": round(median, 4),
            "min_score": round(min(scores), 4),
            "max_score": round(max(scores), 4),
            "std_score": round(math.sqrt(variance), 4),
            "mean_duration_s": round(sum(durations) / len(durations), 4),
        }

    def pass_rate(self, results: list[dict[str, Any]]) -> float:
        """Return the fraction of results that passed.

        Args:
            results: List of result dicts.

        Returns:
            Float in [0.0, 1.0].
        """
        if not results:
            return 0.0
        return sum(1 for r in results if r.get("passed", False)) / len(results)

    def mean_score(self, results: list[dict[str, Any]]) -> float:
        """Return the arithmetic mean of all scores.

        Args:
            results: List of result dicts.

        Returns:
            Float in [0.0, 1.0].
        """
        if not results:
            return 0.0
        scores = [float(r.get("score", 0.0)) for r in results]
        return sum(scores) / len(scores)

    # ------------------------------------------------------------------
    # Per-tag breakdown
    # ------------------------------------------------------------------

    def breakdown_by_tag(
        self,
        results: list[dict[str, Any]],
        tag_key: str = "category",
    ) -> dict[str, dict[str, Any]]:
        """Aggregate scores grouped by a metadata tag.

        Args:
            results: List of result dicts.
            tag_key: The metadata key to group by.

        Returns:
            Dict mapping tag value -> aggregate stats dict.
        """
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in results:
            tag = str(r.get("metadata", {}).get(tag_key, "untagged"))
            groups.setdefault(tag, []).append(r)

        return {tag: self.aggregate(group) for tag, group in groups.items()}
