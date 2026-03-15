"""
Eval — defines a single evaluation unit.

An Eval encapsulates a prompt, expected output, grading function,
and optional metadata. Collections of Evals are the input to EvalHarness.
"""

from __future__ import annotations

import csv
import json
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field


class Eval(BaseModel):
    """A single evaluation unit.

    Attributes:
        id: Unique identifier for this eval. Auto-generated if not provided.
        prompt: The input prompt to send to the model under test.
        expected: The expected/reference output. May be a string, list, or
                  any structure the grader understands.
        grader: A callable(output, expected) -> float in [0.0, 1.0].
                Defaults to exact_match if not supplied at runtime.
        metadata: Arbitrary key-value pairs (tags, categories, notes, etc.).
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    prompt: str
    expected: Any
    grader: Optional[str] = None  # grader name; resolved at run time
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def load_from_json(cls, path: str | Path) -> list["Eval"]:
        """Load a list of Evals from a JSON file.

        The file must be either:
        - A JSON array of eval objects, or
        - A single eval object.

        Each object may contain: id, prompt, expected, grader, metadata.

        Args:
            path: Absolute or relative path to the JSON file.

        Returns:
            List of Eval instances.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the JSON structure is not recognised.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Eval file not found: {path}")

        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        if isinstance(data, dict):
            data = [data]

        if not isinstance(data, list):
            raise ValueError(
                f"Expected a JSON array or object in {path}, got {type(data).__name__}"
            )

        evals: list[Eval] = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"Item {i} in {path} is not a JSON object")
            evals.append(cls(**item))

        return evals

    @classmethod
    def load_from_csv(cls, path: str | Path) -> list["Eval"]:
        """Load a list of Evals from a CSV file.

        Required columns: prompt, expected
        Optional columns: id, grader, and any additional columns which are
                          stored in metadata.

        Args:
            path: Absolute or relative path to the CSV file.

        Returns:
            List of Eval instances.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If required columns are missing.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Eval file not found: {path}")

        evals: list[Eval] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                return evals

            required = {"prompt", "expected"}
            missing = required - set(reader.fieldnames)
            if missing:
                raise ValueError(
                    f"CSV {path} is missing required columns: {missing}"
                )

            reserved = {"id", "prompt", "expected", "grader"}
            for row in reader:
                meta = {k: v for k, v in row.items() if k not in reserved}
                evals.append(
                    cls(
                        id=row.get("id") or str(uuid.uuid4()),
                        prompt=row["prompt"],
                        expected=row["expected"],
                        grader=row.get("grader") or None,
                        metadata=meta,
                    )
                )

        return evals

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict (excludes callable grader)."""
        return {
            "id": self.id,
            "prompt": self.prompt,
            "expected": self.expected,
            "grader": self.grader,
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        snippet = self.prompt[:50].replace("\n", " ")
        return f"Eval(id={self.id!r}, prompt={snippet!r}...)"
