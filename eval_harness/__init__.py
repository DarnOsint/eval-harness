"""
eval-harness — A test harness for evaluating LLM outputs.

Run evals, score responses, compare models, and track regressions.
"""

from .harness import EvalHarness
from .eval import Eval
from .graders import exact_match, contains, regex_match, llm_grader
from .scorer import Scorer
from .reporter import EvalReporter
from .dataset import EvalDataset

__version__ = "0.1.0"
__author__ = "DarnOsint"

__all__ = [
    "EvalHarness",
    "Eval",
    "exact_match",
    "contains",
    "regex_match",
    "llm_grader",
    "Scorer",
    "EvalReporter",
    "EvalDataset",
]
