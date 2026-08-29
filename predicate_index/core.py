"""
Core implementation of PredicateIndex.

Uses per-attribute inverted indexes (hash maps for equality, sorted lists
with binary search for range conditions) to match incoming events against
stored predicates in sub-linear time.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

# Supported operators
EQ = "$eq"
NE = "$ne"
GT = "$gt"
GTE = "$gte"
LT = "$lt"
LTE = "$lte"
IN = "$in"

_OPERATORS = {EQ, NE, GT, GTE, LT, LTE, IN}


@dataclass
class Condition:
    """A single atomic condition: attribute <op> value."""
    attribute: str
    operator: str
    value: Any


@dataclass
class Predicate:
    """A stored predicate consisting of one or more conditions."""
    id: int
    conditions: list[Condition]
    mode: str = "and"
    metadata: Any = None


class _AttributeIndex:
    """Per-attribute index that accelerates condition evaluation."""

    __slots__ = (
        "eq_index", "ne_index", "ne_pred_ids", "in_index",
        "gt_entries", "gte_entries", "lt_entries", "lte_entries",
        "_gt_sorted", "_gte_sorted", "_lt_sorted", "_lte_sorted",
    )

    def __init__(self) -> None:
        self.eq_index: dict[Any, set[int]] = defaultdict(set)
        self.ne_index: dict[Any, set[int]] = defaultdict(set)
        self.ne_pred_ids: set[int] = set()
        self.in_index: dict[Any, set[int]] = defaultdict(set)

        self.gt_entries: list[tuple[float, int]] = []
        self.gte_entries: list[tuple[float, int]] = []
        self.lt_entries: list[tuple[float, int]] = []
        self.lte_entries: list[tuple[float, int]] = []

        self._gt_sorted = True
        self._gte_sorted = True
        self._lt_sorted = True
        self._lte_sorted = True

    def add(self, pred_id: int, operator: str, value: Any) -> None:
        if operator == EQ:
            self.eq_index[value].add(pred_id)
        elif operator == NE:
            self.ne_index[value].add(pred_id)
            self.ne_pred_ids.add(pred_id)
        elif operator == GT:
            self.gt_entries.append((value, pred_id))
            self._gt_sorted = False
        elif operator == GTE:
            self.gte_entries.append((value, pred_id))
            self._gte_sorted = False
        elif operator == LT:
            self.lt_entries.append((value, pred_id))
            self._lt_sorted = False
        elif operator == LTE:
            self.lte_entries.append((value, pred_id))
            self._lte_sorted = False
        elif operator == IN:
            for v in value:
                self.in_index[v].add(pred_id)

    def remove(self, pred_id: int, operator: str, value: Any) -> None:
        if operator == EQ:
            self.eq_index[value].discard(pred_id)
            if not self.eq_index[value]:
                del self.eq_index[value]
        elif operator == NE:
            self.ne_index[value].discard(pred_id)
            if not self.ne_index[value]:
                del self.ne_index[value]
            if not any(pred_id in s for s in self.ne_index.values()):
                self.ne_pred_ids.discard(pred_id)
        elif operator == GT:
            self.gt_entries = [(t, p) for t, p in self.gt_entries if p != pred_id]
        elif operator == GTE:
            self.gte_entries = [(t, p) for t, p in self.gte_entries if p != pred_id]
        elif operator == LT:
            self.lt_entries = [(t, p) for t, p in self.lt_entries if p != pred_id]
        elif operator == LTE:
            self.lte_entries = [(t, p) for t, p in self.lte_entries if p != pred_id]
        elif operator == IN:
            for v in value:
                self.in_index[v].discard(pred_id)
                if not self.in_index[v]:
                    del self.in_index[v]

    def _ensure_sorted(self) -> None:
        if not self._gt_sorted:
            self.gt_entries.sort()
            self._gt_sorted = True
        if not self._gte_sorted:
            self.gte_entries.sort()
            self._gte_sorted = True
        if not self._lt_sorted:
            self.lt_entries.sort()
            self._lt_sorted = True
        if not self._lte_sorted:
            self.lte_entries.sort()
            self._lte_sorted = True

    def find_satisfied(self, value: Any) -> dict[int, int]:
        """Return {pred_id: count_of_satisfied_conditions} for this value."""
        self._ensure_sorted()
        counts: dict[int, int] = defaultdict(int)

        # Equality
        if value in self.eq_index:
            for pid in self.eq_index[value]:
                counts[pid] += 1

        # IN
        if value in self.in_index:
            for pid in self.in_index[value]:
                counts[pid] += 1

        # NE: all NE predicates pass EXCEPT those that exclude this value
        excluded = self.ne_index.get(value, set())
        for pid in self.ne_pred_ids:
            if pid not in excluded:
                counts[pid] += 1

        # GT: event_value > threshold -> all entries with threshold < value
        if self.gt_entries:
            keys = [t for t, _ in self.gt_entries]
            idx = bisect_left(keys, value)
            for i in range(idx):
                counts[self.gt_entries[i][1]] += 1

        # GTE: event_value >= threshold -> all entries with threshold <= value
        if self.gte_entries:
            keys = [t for t, _ in self.gte_entries]
            idx = bisect_right(keys, value)
            for i in range(idx):
                counts[self.gte_entries[i][1]] += 1

        # LT: event_value < threshold -> all entries with threshold > value
        if self.lt_entries:
            keys = [t for t, _ in self.lt_entries]
            idx = bisect_right(keys, value)
            for i in range(idx, len(self.lt_entries)):
                counts[self.lt_entries[i][1]] += 1

        # LTE: event_value <= threshold -> all entries with threshold >= value
        if self.lte_entries:
            keys = [t for t, _ in self.lte_entries]
            idx = bisect_left(keys, value)
            for i in range(idx, len(self.lte_entries)):
                counts[self.lte_entries[i][1]] += 1

        return counts


class PredicateIndex:
    """
    A data structure that indexes predicates (rules/conditions) and
    efficiently finds all predicates matching a given event.

    Each predicate is a dict of {attribute: condition_spec}.
    Condition specs can be:
      - A bare value:    {"region": "us-east"}            -> equality
      - An operator dict: {"cpu": {"$gt": 80}}            -> comparison
      - Multiple ops:    {"age": {"$gte": 18, "$lt": 65}} -> range

    Supported operators: $eq, $ne, $gt, $gte, $lt, $lte, $in

    Predicates support two modes:
      - "and" (default): ALL conditions must be satisfied
      - "or": ANY condition must be satisfied
    """

    def __init__(self) -> None:
        self._predicates: dict[int, Predicate] = {}
        self._indexes: dict[str, _AttributeIndex] = {}
        self._next_id: int = 0

    def _get_index(self, attr: str) -> _AttributeIndex:
        if attr not in self._indexes:
            self._indexes[attr] = _AttributeIndex()
        return self._indexes[attr]

    def add(
        self,
        conditions: dict[str, Any],
        mode: str = "and",
        metadata: Any = None,
    ) -> int:
        """
        Add a predicate. Returns its unique ID.

        Args:
            conditions: Mapping of attribute names to condition specs.
            mode: "and" (all must match) or "or" (any must match).
            metadata: Arbitrary data attached to this predicate.

        Returns:
            Integer predicate ID.
        """
        pred_id = self._next_id
        self._next_id += 1

        parsed: list[Condition] = []
        for attr, spec in conditions.items():
            if not isinstance(spec, dict):
                spec = {EQ: spec}
            for op, val in spec.items():
                if op not in _OPERATORS:
                    raise ValueError(f"Unknown operator: {op}")
                cond = Condition(attribute=attr, operator=op, value=val)
                parsed.append(cond)
                self._get_index(attr).add(pred_id, op, val)

        self._predicates[pred_id] = Predicate(
            id=pred_id, conditions=parsed, mode=mode, metadata=metadata,
        )
        return pred_id

    def remove(self, pred_id: int) -> bool:
        """Remove a predicate by ID. Returns True if it existed."""
        pred = self._predicates.pop(pred_id, None)
        if pred is None:
            return False
        for cond in pred.conditions:
            self._get_index(cond.attribute).remove(
                pred_id, cond.operator, cond.value,
            )
        return True

    def match(self, event: dict[str, Any]) -> list[int]:
        """
        Find all predicate IDs whose conditions are satisfied by the event.

        Args:
            event: Mapping of attribute names to values.

        Returns:
            List of matching predicate IDs.
        """
        satisfied: dict[int, int] = defaultdict(int)

        for attr, value in event.items():
            if attr in self._indexes:
                attr_counts = self._indexes[attr].find_satisfied(value)
                for pid, count in attr_counts.items():
                    satisfied[pid] += count

        results: list[int] = []
        for pid, count in satisfied.items():
            pred = self._predicates[pid]
            if pred.mode == "and" and count >= len(pred.conditions):
                results.append(pid)
            elif pred.mode == "or" and count >= 1:
                results.append(pid)
        return results

    def match_with_metadata(
        self, event: dict[str, Any],
    ) -> list[tuple[int, Any]]:
        """Like match() but returns (pred_id, metadata) tuples."""
        return [
            (pid, self._predicates[pid].metadata)
            for pid in self.match(event)
        ]

    def get(self, pred_id: int) -> Predicate | None:
        """Retrieve a predicate by ID."""
        return self._predicates.get(pred_id)

    @property
    def size(self) -> int:
        return len(self._predicates)

    def __len__(self) -> int:
        return len(self._predicates)

    def __contains__(self, pred_id: int) -> bool:
        return pred_id in self._predicates

    def __repr__(self) -> str:
        return f"PredicateIndex(size={self.size})"
