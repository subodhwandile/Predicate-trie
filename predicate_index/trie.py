"""
PredicateTrie — A novel trie-based data structure for predicate indexing.

Unlike the flat PredicateIndex (which maintains independent per-attribute
indexes), PredicateTrie organizes predicates into a tree where common
condition prefixes are shared.

Architecture:

    Root (_TrieNode)
    ├── attr="region"
    │   ├── [eq:"us-east"] → _TrieNode
    │   │   ├── attr="cpu"
    │   │   │   ├── [gt:80] → terminal: {P1}
    │   │   │   └── [gt:90] → terminal: {P2}
    │   │   └── terminal: {P3}         ← region-only predicate
    │   └── [eq:"eu-west"] → _TrieNode
    │       └── ...
    └── attr="cpu"
        └── [gt:95] → terminal: {P4}   ← cpu-only predicate

Each _TrieNode holds per-attribute branches (_AttrBranch). Each branch
uses indexed lookups (hash maps for equality, sorted lists with binary
search for ranges) to find matching children.

How it wins:
  - Structural sharing: 10,000 predicates with region="us-east" share ONE
    hash lookup at the root instead of 10,000 independent checks.
  - Early pruning: if the first condition fails, entire subtrees are skipped.
  - Narrowing: deeper nodes have fewer branches (less work per level).

Complexity:
  - add():   O(k) where k = number of conditions in the predicate
  - match(): O(A * B_avg * D) where A = attributes in event,
             B_avg = average matching branches per level, D = trie depth.
             In practice, B_avg << n (total predicates), giving sub-linear matching.
  - remove(): O(k) path traversal + O(1) terminal removal
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from predicate_index.core import (
    Condition,
    Predicate,
    EQ, NE, GT, GTE, LT, LTE, IN,
    _OPERATORS,
)


class _AttrBranch:
    """
    Indexed branches for conditions on one attribute at a trie node.

    Supports O(1) equality lookup, O(log n) range lookup via binary search,
    and linear NE/IN checks (typically few entries).
    """

    __slots__ = (
        "eq", "ne", "in_sets",
        "gt", "gte", "lt", "lte",
        "_gt_sorted", "_gte_sorted", "_lt_sorted", "_lte_sorted",
    )

    def __init__(self) -> None:
        self.eq: dict[Any, _TrieNode] = {}
        self.ne: dict[Any, _TrieNode] = {}
        self.in_sets: list[tuple[frozenset, _TrieNode]] = []

        self.gt: list[tuple[Any, _TrieNode]] = []
        self.gte: list[tuple[Any, _TrieNode]] = []
        self.lt: list[tuple[Any, _TrieNode]] = []
        self.lte: list[tuple[Any, _TrieNode]] = []

        self._gt_sorted = True
        self._gte_sorted = True
        self._lt_sorted = True
        self._lte_sorted = True

    # ── Insertion ───────────────────────────────────────────────

    def insert(self, op: str, value: Any) -> _TrieNode:
        """Insert or find a condition branch. Returns the child node."""
        if op == EQ:
            if value not in self.eq:
                self.eq[value] = _TrieNode()
            return self.eq[value]

        if op == NE:
            if value not in self.ne:
                self.ne[value] = _TrieNode()
            return self.ne[value]

        if op == IN:
            fs = frozenset(value)
            for s, node in self.in_sets:
                if s == fs:
                    return node
            node = _TrieNode()
            self.in_sets.append((fs, node))
            return node

        # Range operators — share node for identical thresholds
        if op == GT:
            return self._insert_range(self.gt, value, "_gt_sorted")
        if op == GTE:
            return self._insert_range(self.gte, value, "_gte_sorted")
        if op == LT:
            return self._insert_range(self.lt, value, "_lt_sorted")
        if op == LTE:
            return self._insert_range(self.lte, value, "_lte_sorted")

        raise ValueError(f"Unknown operator: {op}")

    def _insert_range(
        self,
        entries: list[tuple[Any, _TrieNode]],
        threshold: Any,
        flag: str,
    ) -> _TrieNode:
        for t, node in entries:
            if t == threshold:
                return node
        node = _TrieNode()
        entries.append((threshold, node))
        setattr(self, flag, False)
        return node

    # ── Lookup for exact condition (used by remove) ─────────────

    def find_exact(self, op: str, value: Any) -> _TrieNode | None:
        """Find the child node for an exact condition (not event matching)."""
        if op == EQ:
            return self.eq.get(value)
        if op == NE:
            return self.ne.get(value)
        if op == IN:
            fs = frozenset(value)
            for s, node in self.in_sets:
                if s == fs:
                    return node
            return None
        entries = {GT: self.gt, GTE: self.gte, LT: self.lt, LTE: self.lte}[op]
        for t, node in entries:
            if t == value:
                return node
        return None

    # ── Match ───────────────────────────────────────────────────

    def _ensure_sorted(self) -> None:
        if not self._gt_sorted:
            self.gt.sort(key=lambda x: x[0])
            self._gt_sorted = True
        if not self._gte_sorted:
            self.gte.sort(key=lambda x: x[0])
            self._gte_sorted = True
        if not self._lt_sorted:
            self.lt.sort(key=lambda x: x[0])
            self._lt_sorted = True
        if not self._lte_sorted:
            self.lte.sort(key=lambda x: x[0])
            self._lte_sorted = True

    def find_matching(self, value: Any) -> list[_TrieNode]:
        """Find all child nodes whose conditions are satisfied by value."""
        self._ensure_sorted()
        children: list[_TrieNode] = []

        # EQ: O(1)
        node = self.eq.get(value)
        if node is not None:
            children.append(node)

        # NE: O(k) where k = unique NE values (typically small)
        for ne_val, node in self.ne.items():
            if value != ne_val:
                children.append(node)

        # IN: O(k) where k = unique IN sets
        for val_set, node in self.in_sets:
            if value in val_set:
                children.append(node)

        # GT: value > threshold → all thresholds < value
        if self.gt:
            keys = [t for t, _ in self.gt]
            idx = bisect_left(keys, value)
            for i in range(idx):
                children.append(self.gt[i][1])

        # GTE: value >= threshold → all thresholds <= value
        if self.gte:
            keys = [t for t, _ in self.gte]
            idx = bisect_right(keys, value)
            for i in range(idx):
                children.append(self.gte[i][1])

        # LT: value < threshold → all thresholds > value
        if self.lt:
            keys = [t for t, _ in self.lt]
            idx = bisect_right(keys, value)
            for i in range(idx, len(self.lt)):
                children.append(self.lt[i][1])

        # LTE: value <= threshold → all thresholds >= value
        if self.lte:
            keys = [t for t, _ in self.lte]
            idx = bisect_left(keys, value)
            for i in range(idx, len(self.lte)):
                children.append(self.lte[i][1])

        return children

    def all_children(self) -> list[_TrieNode]:
        """Return all child nodes (for stats/traversal)."""
        children: list[_TrieNode] = []
        children.extend(self.eq.values())
        children.extend(self.ne.values())
        seen: set[int] = set()
        for _, node in self.in_sets:
            nid = id(node)
            if nid not in seen:
                seen.add(nid)
                children.append(node)
        children.extend(n for _, n in self.gt)
        children.extend(n for _, n in self.gte)
        children.extend(n for _, n in self.lt)
        children.extend(n for _, n in self.lte)
        return children


class _TrieNode:
    """
    A node in the predicate trie.

    Each node holds per-attribute branches (indexed lookups) and a set
    of terminal predicate IDs (predicates fully matched at this point).
    """

    __slots__ = ("branches", "terminals")

    def __init__(self) -> None:
        self.branches: dict[str, _AttrBranch] = {}
        self.terminals: set[int] = set()

    def get_branch(self, attr: str) -> _AttrBranch:
        if attr not in self.branches:
            self.branches[attr] = _AttrBranch()
        return self.branches[attr]


class PredicateTrie:
    """
    A trie-based data structure for efficient predicate matching.

    Predicates with common conditions share trie nodes, enabling
    sub-linear matching through structural sharing and early pruning.

    Usage:
        trie = PredicateTrie()
        p1 = trie.add({"cpu": {"$gt": 80}, "region": "us-east"})
        trie.match({"cpu": 95, "region": "us-east"})  # -> [p1]
    """

    def __init__(self) -> None:
        self._root = _TrieNode()
        self._predicates: dict[int, Predicate] = {}
        self._sorted_cache: dict[int, list[Condition]] = {}
        self._next_id: int = 0

    def add(
        self,
        conditions: dict[str, Any],
        mode: str = "and",
        metadata: Any = None,
    ) -> int:
        """
        Add a predicate. Returns its unique ID.

        Conditions are sorted by attribute name for consistent trie paths.
        Predicates sharing the same conditions prefix share trie nodes.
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
                parsed.append(Condition(attr, op, val))

        pred = Predicate(
            id=pred_id, conditions=parsed, mode=mode, metadata=metadata,
        )
        self._predicates[pred_id] = pred

        # Sort: equality/IN first (best sharing), then range, then NE.
        # Within each group, sort by attribute name for stability.
        _OP_ORDER = {EQ: 0, IN: 0, GTE: 1, GT: 1, LTE: 1, LT: 1, NE: 2}
        sorted_conds = sorted(
            parsed,
            key=lambda c: (_OP_ORDER.get(c.operator, 9), c.attribute, c.operator),
        )
        self._sorted_cache[pred_id] = sorted_conds

        if mode == "or":
            for cond in sorted_conds:
                child = self._root.get_branch(cond.attribute).insert(
                    cond.operator, cond.value,
                )
                child.terminals.add(pred_id)
        else:
            node = self._root
            for cond in sorted_conds:
                child = node.get_branch(cond.attribute).insert(
                    cond.operator, cond.value,
                )
                node = child
            node.terminals.add(pred_id)

        return pred_id

    def remove(self, pred_id: int) -> bool:
        """Remove a predicate by ID. Returns True if it existed."""
        pred = self._predicates.pop(pred_id, None)
        if pred is None:
            return False

        sorted_conds = self._sorted_cache.pop(pred_id)

        if pred.mode == "or":
            for cond in sorted_conds:
                branch = self._root.branches.get(cond.attribute)
                if branch:
                    child = branch.find_exact(cond.operator, cond.value)
                    if child:
                        child.terminals.discard(pred_id)
        else:
            node = self._root
            for cond in sorted_conds:
                branch = node.branches.get(cond.attribute)
                if branch is None:
                    break
                child = branch.find_exact(cond.operator, cond.value)
                if child is None:
                    break
                node = child
            node.terminals.discard(pred_id)

        return True

    def match(self, event: dict[str, Any]) -> list[int]:
        """
        Find all predicate IDs matching the event.

        Traverses the trie from root, following matching branches at each
        node. Entire subtrees are skipped when conditions don't match.
        """
        results: set[int] = set()
        self._traverse(self._root, event, results)
        return list(results)

    def _traverse(
        self,
        node: _TrieNode,
        event: dict[str, Any],
        results: set[int],
    ) -> None:
        # Collect predicates that terminate at this node
        if node.terminals:
            results.update(node.terminals)

        # For each attribute branch, check if the event has a matching value
        for attr, branch in node.branches.items():
            if attr in event:
                for child in branch.find_matching(event[attr]):
                    self._traverse(child, event, results)

    def match_with_metadata(
        self,
        event: dict[str, Any],
    ) -> list[tuple[int, Any]]:
        """Like match() but returns (pred_id, metadata) tuples."""
        return [
            (pid, self._predicates[pid].metadata)
            for pid in self.match(event)
        ]

    def get(self, pred_id: int) -> Predicate | None:
        """Retrieve a predicate by ID."""
        return self._predicates.get(pred_id)

    def stats(self) -> dict[str, Any]:
        """Return statistics about the trie structure."""
        node_count = 0
        max_depth = 0
        branch_count = 0
        shared_nodes = 0

        def _walk(node: _TrieNode, depth: int) -> None:
            nonlocal node_count, max_depth, branch_count, shared_nodes
            node_count += 1
            if depth > max_depth:
                max_depth = depth
            if len(node.terminals) > 1:
                shared_nodes += 1
            for branch in node.branches.values():
                children = branch.all_children()
                branch_count += len(children)
                for child in children:
                    _walk(child, depth + 1)

        _walk(self._root, 0)
        return {
            "predicates": self.size,
            "nodes": node_count,
            "branches": branch_count,
            "max_depth": max_depth,
            "shared_nodes": shared_nodes,
        }

    @property
    def size(self) -> int:
        return len(self._predicates)

    def __len__(self) -> int:
        return len(self._predicates)

    def __contains__(self, pred_id: int) -> bool:
        return pred_id in self._predicates

    def __repr__(self) -> str:
        return f"PredicateTrie(size={self.size})"
