"""
Graders — scoring functions for LLM outputs.

Each grader is a pure function with the signature:
    grader(output: str, expected: Any, **kwargs) -> float

The return value is always a float in [0.0, 1.0].
1.0 = perfect match / fully correct.
0.0 = no match / completely incorrect.

Graders can be referenced by name (string) inside Eval.grader, and the
EvalHarness will resolve them via GRADER_REGISTRY.
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# Registry — maps grader name strings to callables
# ---------------------------------------------------------------------------

GRADER_REGISTRY: dict[str, Any] = {}


def _register(name: str):
    """Decorator to register a grader function by name."""
    def decorator(fn):
        GRADER_REGISTRY[name] = fn
        return fn
    return decorator


# ---------------------------------------------------------------------------
# Built-in graders
# ---------------------------------------------------------------------------

@_register("exact_match")
def exact_match(output: str, expected: Any, **kwargs) -> float:
    """Return 1.0 if output exactly equals expected (after stripping whitespace).

    Comparison is case-sensitive by default.

    Args:
        output: The model's raw output string.
        expected: The reference answer (converted to str for comparison).
        case_sensitive: Keyword arg (bool). Default True.

    Returns:
        1.0 on exact match, 0.0 otherwise.
    """
    case_sensitive: bool = kwargs.get("case_sensitive", True)
    a = str(output).strip()
    b = str(expected).strip()
    if not case_sensitive:
        a = a.lower()
        b = b.lower()
    return 1.0 if a == b else 0.0


@_register("contains")
def contains(output: str, expected: Any, **kwargs) -> float:
    """Return 1.0 if the expected string appears anywhere in output.

    Args:
        output: The model's raw output string.
        expected: The substring to look for (converted to str).
        case_sensitive: Keyword arg (bool). Default True.

    Returns:
        1.0 if expected is a substring of output, 0.0 otherwise.
    """
    case_sensitive: bool = kwargs.get("case_sensitive", True)
    a = str(output)
    b = str(expected)
    if not case_sensitive:
        a = a.lower()
        b = b.lower()
    return 1.0 if b in a else 0.0


@_register("regex_match")
def regex_match(output: str, pattern: Any, **kwargs) -> float:
    """Return 1.0 if the regex pattern matches anywhere in output.

    Args:
        output: The model's raw output string.
        pattern: A regex pattern string. (expected field is used as the pattern.)
        flags: Keyword arg (int). re module flags. Default 0.

    Returns:
        1.0 if re.search finds a match, 0.0 otherwise.
    """
    flags: int = kwargs.get("flags", 0)
    try:
        return 1.0 if re.search(str(pattern), str(output), flags) else 0.0
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern {pattern!r}: {exc}") from exc


@_register("llm_grader")
def llm_grader(
    output: str,
    expected: Any,
    criteria: str = "Is the output correct and complete?",
    model_fn=None,
    **kwargs,
) -> float:
    """Score output using another LLM as the judge.

    This grader sends the output and expected answer to an LLM judge and
    parses a numeric score from its response.

    Args:
        output: The model's raw output string.
        expected: The reference answer.
        criteria: Natural-language description of what makes a good answer.
        model_fn: A callable(prompt: str) -> str that calls the judge LLM.
                  When None, falls back to a heuristic contains-based score
                  so the harness can run without an API key in tests.
        **kwargs: Forwarded to model_fn if provided.

    Returns:
        Float in [0.0, 1.0] parsed from the judge's response.
    """
    judge_prompt = (
        f"You are an impartial evaluator.\n\n"
        f"Criteria: {criteria}\n\n"
        f"Reference answer:\n{expected}\n\n"
        f"Model output:\n{output}\n\n"
        "Score the model output on a scale from 0 to 10, where 10 is perfect.\n"
        "Reply with ONLY a single integer between 0 and 10."
    )

    if model_fn is None:
        # Fallback: simple heuristic when no judge LLM is available.
        score = contains(output, expected, case_sensitive=False)
        return score

    raw_response: str = model_fn(judge_prompt)

    # Parse the first integer found in the response.
    numbers = re.findall(r"\b([0-9]|10)\b", raw_response)
    if not numbers:
        raise ValueError(
            f"llm_grader: could not parse a score from judge response: {raw_response!r}"
        )
    score = int(numbers[0])
    return max(0.0, min(1.0, score / 10.0))


@_register("f1_score")
def f1_score(output: str, expected: Any, **kwargs) -> float:
    """Token-level F1 score between output and expected.

    Useful for reading-comprehension style tasks (e.g., SQuAD).

    Args:
        output: The model's raw output string.
        expected: The reference answer string.

    Returns:
        F1 score as a float in [0.0, 1.0].
    """
    def _tokens(text: str) -> list[str]:
        return re.sub(r"[^a-z0-9\s]", "", str(text).lower()).split()

    pred_tokens = _tokens(output)
    ref_tokens = _tokens(expected)

    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_set = {}
    for t in pred_tokens:
        pred_set[t] = pred_set.get(t, 0) + 1

    ref_set = {}
    for t in ref_tokens:
        ref_set[t] = ref_set.get(t, 0) + 1

    common = sum(min(pred_set.get(t, 0), ref_set.get(t, 0)) for t in ref_set)

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Public helper — resolve a grader by name
# ---------------------------------------------------------------------------

def get_grader(name: str):
    """Return a registered grader callable by name.

    Args:
        name: The registered grader name (e.g. "exact_match").

    Returns:
        The grader callable.

    Raises:
        KeyError: If the name is not found in the registry.
    """
    if name not in GRADER_REGISTRY:
        available = ", ".join(sorted(GRADER_REGISTRY))
        raise KeyError(
            f"Grader {name!r} not found. Available graders: {available}"
        )
    return GRADER_REGISTRY[name]
