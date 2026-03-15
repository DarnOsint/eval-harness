"""
EvalDataset — a managed collection of Eval objects.

Supports loading from disk, sampling, filtering by metadata tag,
adding new evals, and persisting back to JSON or CSV.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Optional

from .eval import Eval


class EvalDataset:
    """A managed, iterable collection of Eval objects.

    Args:
        evals: Optional initial list of Eval instances.
        name: Human-readable dataset name (used in serialisation).
    """

    def __init__(
        self,
        evals: Optional[list[Eval]] = None,
        name: str = "unnamed",
    ) -> None:
        self._evals: list[Eval] = list(evals or [])
        self.name = name

    # ------------------------------------------------------------------
    # Class-level factory
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path, name: Optional[str] = None) -> "EvalDataset":
        """Load an EvalDataset from a JSON or CSV file.

        The file format is inferred from the extension:
        - .json → Eval.load_from_json()
        - .csv  → Eval.load_from_csv()

        Args:
            path: Path to the dataset file.
            name: Optional dataset name. Defaults to the file stem.

        Returns:
            An EvalDataset populated from the file.

        Raises:
            ValueError: If the file extension is not recognised.
            FileNotFoundError: If the file does not exist.
        """
        path = Path(path)
        dataset_name = name or path.stem

        ext = path.suffix.lower()
        if ext == ".json":
            evals = Eval.load_from_json(path)
        elif ext == ".csv":
            evals = Eval.load_from_csv(path)
        else:
            raise ValueError(
                f"Unsupported file extension {ext!r}. "
                "Expected '.json' or '.csv'."
            )

        return cls(evals=evals, name=dataset_name)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add(self, eval_: Eval) -> None:
        """Append a single Eval to the dataset.

        Args:
            eval_: The Eval to add.
        """
        self._evals.append(eval_)

    def add_many(self, evals: list[Eval]) -> None:
        """Append multiple Evals to the dataset.

        Args:
            evals: List of Eval instances.
        """
        self._evals.extend(evals)

    def remove(self, eval_id: str) -> bool:
        """Remove an Eval by id.

        Args:
            eval_id: The id of the Eval to remove.

        Returns:
            True if an eval was removed, False if not found.
        """
        before = len(self._evals)
        self._evals = [e for e in self._evals if e.id != eval_id]
        return len(self._evals) < before

    def clear(self) -> None:
        """Remove all Evals from the dataset."""
        self._evals.clear()

    # ------------------------------------------------------------------
    # Querying and filtering
    # ------------------------------------------------------------------

    def filter_by_tag(self, tag: str, tag_key: str = "tags") -> "EvalDataset":
        """Return a new EvalDataset containing only evals with the given tag.

        Tags are looked up in eval.metadata[tag_key]. The value may be:
        - A string: matched if it equals tag.
        - A list: matched if tag is an element.

        Args:
            tag: The tag value to filter by.
            tag_key: The metadata key that holds tags. Default "tags".

        Returns:
            A new EvalDataset with matching evals.
        """
        filtered = []
        for ev in self._evals:
            value = ev.metadata.get(tag_key)
            if value is None:
                continue
            if isinstance(value, list):
                if tag in value:
                    filtered.append(ev)
            else:
                if str(value) == tag:
                    filtered.append(ev)

        return EvalDataset(evals=filtered, name=f"{self.name}[tag={tag}]")

    def filter_by_metadata(self, **conditions) -> "EvalDataset":
        """Return a new EvalDataset where metadata matches all conditions.

        Args:
            **conditions: Key-value pairs that must match in eval.metadata.

        Returns:
            A new EvalDataset with matching evals.
        """
        filtered = [
            ev for ev in self._evals
            if all(ev.metadata.get(k) == v for k, v in conditions.items())
        ]
        return EvalDataset(evals=filtered, name=self.name)

    def sample(self, n: int, seed: Optional[int] = None) -> "EvalDataset":
        """Return a new EvalDataset with a random sample of n evals.

        Args:
            n: Number of evals to sample. If n >= len(self), returns all.
            seed: Optional random seed for reproducibility.

        Returns:
            A new EvalDataset containing the sampled evals.
        """
        rng = random.Random(seed)
        population = list(self._evals)
        k = min(n, len(population))
        sampled = rng.sample(population, k)
        return EvalDataset(evals=sampled, name=f"{self.name}[sample={k}]")

    def get(self, eval_id: str) -> Optional[Eval]:
        """Look up a single Eval by id.

        Args:
            eval_id: The eval id to find.

        Returns:
            The Eval, or None if not found.
        """
        for ev in self._evals:
            if ev.id == eval_id:
                return ev
        return None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Persist the dataset to disk as JSON or CSV.

        Format is inferred from the file extension (.json or .csv).

        Args:
            path: Destination file path.

        Returns:
            Resolved Path of the written file.

        Raises:
            ValueError: If the file extension is not recognised.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower()

        if ext == ".json":
            self._save_json(path)
        elif ext == ".csv":
            self._save_csv(path)
        else:
            raise ValueError(
                f"Unsupported file extension {ext!r}. "
                "Expected '.json' or '.csv'."
            )

        return path.resolve()

    def _save_json(self, path: Path) -> None:
        data = [ev.to_dict() for ev in self._evals]
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _save_csv(self, path: Path) -> None:
        if not self._evals:
            path.write_text("id,prompt,expected,grader\n", encoding="utf-8")
            return

        # Collect all metadata keys across all evals for consistent columns
        meta_keys: list[str] = []
        seen: set[str] = set()
        for ev in self._evals:
            for k in ev.metadata:
                if k not in seen:
                    meta_keys.append(k)
                    seen.add(k)

        fieldnames = ["id", "prompt", "expected", "grader"] + meta_keys

        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for ev in self._evals:
                row: dict[str, Any] = {
                    "id": ev.id,
                    "prompt": ev.prompt,
                    "expected": ev.expected,
                    "grader": ev.grader or "",
                }
                for k in meta_keys:
                    row[k] = ev.metadata.get(k, "")
                writer.writerow(row)

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def merge(self, other: "EvalDataset") -> "EvalDataset":
        """Return a new EvalDataset combining self and other.

        Duplicate eval ids from other are skipped.

        Args:
            other: Another EvalDataset to merge in.

        Returns:
            New combined EvalDataset.
        """
        existing_ids = {ev.id for ev in self._evals}
        new_evals = [ev for ev in other._evals if ev.id not in existing_ids]
        return EvalDataset(
            evals=list(self._evals) + new_evals,
            name=f"{self.name}+{other.name}",
        )

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._evals)

    def __iter__(self):
        return iter(self._evals)

    def __getitem__(self, index: int) -> Eval:
        return self._evals[index]

    def __repr__(self) -> str:
        return f"EvalDataset(name={self.name!r}, size={len(self._evals)})"

    @property
    def evals(self) -> list[Eval]:
        """Read-only view of the internal eval list."""
        return list(self._evals)
