"""
EvalReporter — formats and saves evaluation results.

Supports:
- Human-readable Markdown summaries
- JSON export for downstream processing
- Regression detection between two result sets
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .scorer import Scorer


class EvalReporter:
    """Formats, compares, and persists evaluation results.

    Args:
        scorer: A Scorer instance used for aggregation. If None, a default
                Scorer(pass_threshold=1.0) is created.
    """

    def __init__(self, scorer: Optional[Scorer] = None) -> None:
        self.scorer = scorer or Scorer()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        """Return a high-level summary dict for a result set.

        Args:
            results: List of result dicts from EvalHarness.run().

        Returns:
            Dict with aggregate stats and per-model breakdowns.
        """
        agg = self.scorer.aggregate(results)

        # Per-model breakdown
        models: dict[str, list] = {}
        for r in results:
            models.setdefault(r.get("model", "unknown"), []).append(r)

        model_stats = {
            model: self.scorer.aggregate(group)
            for model, group in models.items()
        }

        return {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "overall": agg,
            "by_model": model_stats,
        }

    # ------------------------------------------------------------------
    # Regression check
    # ------------------------------------------------------------------

    def regression_check(
        self,
        baseline: list[dict[str, Any]],
        current: list[dict[str, Any]],
        tolerance: float = 0.01,
    ) -> dict[str, Any]:
        """Compare two result sets and surface regressions.

        A regression is any eval where the current score is materially lower
        than the baseline score (beyond tolerance).

        Args:
            baseline: Previous run results (the reference).
            current: New run results to compare against the baseline.
            tolerance: How much score drop is allowed before flagging as a
                       regression. Default 0.01 (1 percentage point).

        Returns:
            Dict with keys:
                regressions: list of dicts describing each regression
                improvements: list of dicts describing each improvement
                unchanged: int count
                baseline_pass_rate: float
                current_pass_rate: float
                delta_pass_rate: float
                has_regressions: bool
        """
        baseline_map = {r["eval_id"]: r for r in baseline}
        current_map = {r["eval_id"]: r for r in current}

        regressions = []
        improvements = []
        unchanged = 0

        for eval_id, curr in current_map.items():
            base = baseline_map.get(eval_id)
            if base is None:
                continue  # new eval, no baseline to compare

            delta = curr["score"] - base["score"]

            if delta < -tolerance:
                regressions.append(
                    {
                        "eval_id": eval_id,
                        "prompt": curr["prompt"],
                        "baseline_score": base["score"],
                        "current_score": curr["score"],
                        "delta": round(delta, 4),
                        "baseline_output": base.get("output", ""),
                        "current_output": curr.get("output", ""),
                    }
                )
            elif delta > tolerance:
                improvements.append(
                    {
                        "eval_id": eval_id,
                        "prompt": curr["prompt"],
                        "baseline_score": base["score"],
                        "current_score": curr["score"],
                        "delta": round(delta, 4),
                    }
                )
            else:
                unchanged += 1

        base_pr = self.scorer.pass_rate(baseline)
        curr_pr = self.scorer.pass_rate(current)

        return {
            "regressions": sorted(regressions, key=lambda x: x["delta"]),
            "improvements": sorted(
                improvements, key=lambda x: x["delta"], reverse=True
            ),
            "unchanged": unchanged,
            "baseline_pass_rate": round(base_pr, 4),
            "current_pass_rate": round(curr_pr, 4),
            "delta_pass_rate": round(curr_pr - base_pr, 4),
            "has_regressions": len(regressions) > 0,
        }

    # ------------------------------------------------------------------
    # Markdown
    # ------------------------------------------------------------------

    def to_markdown(
        self,
        results: list[dict[str, Any]],
        title: str = "Eval Harness Report",
        include_details: bool = True,
    ) -> str:
        """Render results as a Markdown report string.

        Args:
            results: List of result dicts.
            title: Report title.
            include_details: If True, include a per-eval detail table.

        Returns:
            Multi-line Markdown string.
        """
        summ = self.summary(results)
        overall = summ["overall"]
        ts = summ["generated_at"]

        lines: list[str] = [
            f"# {title}",
            "",
            f"Generated: {ts}",
            "",
            "## Overall Results",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total evals | {overall['total']} |",
            f"| Passed | {overall['passed']} |",
            f"| Failed | {overall['failed']} |",
            f"| Errors | {overall['errors']} |",
            f"| Pass rate | {overall['pass_rate']:.1%} |",
            f"| Mean score | {overall['mean_score']:.4f} |",
            f"| Median score | {overall['median_score']:.4f} |",
            f"| Std deviation | {overall['std_score']:.4f} |",
            f"| Mean latency | {overall['mean_duration_s']:.3f}s |",
            "",
        ]

        # Per-model breakdown
        if summ["by_model"]:
            lines += [
                "## Results by Model",
                "",
                "| Model | Total | Passed | Pass Rate | Mean Score |",
                "|-------|-------|--------|-----------|------------|",
            ]
            for model_name, stats in summ["by_model"].items():
                lines.append(
                    f"| {model_name} | {stats['total']} | {stats['passed']} "
                    f"| {stats['pass_rate']:.1%} | {stats['mean_score']:.4f} |"
                )
            lines.append("")

        # Per-eval detail table
        if include_details and results:
            lines += [
                "## Eval Details",
                "",
                "| # | Eval ID | Model | Score | Passed | Latency |",
                "|---|---------|-------|-------|--------|---------|",
            ]
            for i, r in enumerate(results, 1):
                passed_icon = "✓" if r.get("passed") else "✗"
                lines.append(
                    f"| {i} | `{r['eval_id'][:8]}...` | {r.get('model','?')} "
                    f"| {r.get('score', 0):.3f} | {passed_icon} "
                    f"| {r.get('duration_s', 0):.3f}s |"
                )
            lines.append("")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # JSON export
    # ------------------------------------------------------------------

    def to_json(
        self,
        results: list[dict[str, Any]],
        indent: int = 2,
        include_summary: bool = True,
    ) -> str:
        """Serialise results to a JSON string.

        Args:
            results: List of result dicts.
            indent: JSON indentation level.
            include_summary: If True, wrap results with a summary envelope.

        Returns:
            JSON string.
        """
        if include_summary:
            payload = {
                "summary": self.summary(results),
                "results": results,
            }
        else:
            payload = results  # type: ignore[assignment]

        return json.dumps(payload, indent=indent, default=str)

    # ------------------------------------------------------------------
    # File persistence
    # ------------------------------------------------------------------

    def save_markdown(
        self,
        results: list[dict[str, Any]],
        path: str | Path,
        **kwargs,
    ) -> Path:
        """Write the Markdown report to disk.

        Args:
            results: List of result dicts.
            path: Destination file path.
            **kwargs: Forwarded to to_markdown().

        Returns:
            Resolved Path of the written file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_markdown(results, **kwargs), encoding="utf-8")
        return path.resolve()

    def save_json(
        self,
        results: list[dict[str, Any]],
        path: str | Path,
        **kwargs,
    ) -> Path:
        """Write the JSON export to disk.

        Args:
            results: List of result dicts.
            path: Destination file path.
            **kwargs: Forwarded to to_json().

        Returns:
            Resolved Path of the written file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(results, **kwargs), encoding="utf-8")
        return path.resolve()

    # ------------------------------------------------------------------
    # Regression report
    # ------------------------------------------------------------------

    def regression_markdown(
        self,
        baseline: list[dict[str, Any]],
        current: list[dict[str, Any]],
        tolerance: float = 0.01,
    ) -> str:
        """Render a regression-check report as Markdown.

        Args:
            baseline: Previous result set.
            current: Current result set.
            tolerance: Score delta tolerance.

        Returns:
            Markdown string.
        """
        report = self.regression_check(baseline, current, tolerance)
        ts = datetime.utcnow().isoformat() + "Z"

        lines = [
            "# Regression Report",
            "",
            f"Generated: {ts}",
            "",
            "## Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Baseline pass rate | {report['baseline_pass_rate']:.1%} |",
            f"| Current pass rate | {report['current_pass_rate']:.1%} |",
            f"| Delta | {report['delta_pass_rate']:+.1%} |",
            f"| Regressions | {len(report['regressions'])} |",
            f"| Improvements | {len(report['improvements'])} |",
            f"| Unchanged | {report['unchanged']} |",
            "",
        ]

        if report["regressions"]:
            lines += [
                "## Regressions",
                "",
                "| Eval ID | Baseline | Current | Delta | Prompt |",
                "|---------|----------|---------|-------|--------|",
            ]
            for reg in report["regressions"]:
                prompt_snippet = reg["prompt"][:60].replace("\n", " ")
                lines.append(
                    f"| `{reg['eval_id'][:8]}...` | {reg['baseline_score']:.3f} "
                    f"| {reg['current_score']:.3f} | {reg['delta']:+.3f} "
                    f"| {prompt_snippet} |"
                )
            lines.append("")

        if report["improvements"]:
            lines += [
                "## Improvements",
                "",
                "| Eval ID | Baseline | Current | Delta |",
                "|---------|----------|---------|-------|",
            ]
            for imp in report["improvements"]:
                lines.append(
                    f"| `{imp['eval_id'][:8]}...` | {imp['baseline_score']:.3f} "
                    f"| {imp['current_score']:.3f} | {imp['delta']:+.3f} |"
                )
            lines.append("")

        if not report["has_regressions"]:
            lines += ["**No regressions detected.**", ""]

        return "\n".join(lines)
