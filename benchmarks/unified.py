"""
Unified benchmark: all methods, all workloads, one harness.

Replaces bench.py and ablation.py.  Every number in the paper
comes from this script.

Methods:
  brute-force    – O(N·k) linear scan
  k-index        – counting algorithm (PostLists + threshold; same as v1)
  gryphon-alpha  – trie with alphabetical attribute order  (poor Gryphon)
  gryphon-best   – trie with domain-optimal attribute order (fair Gryphon)
  range-first    – trie: range → EQ → NE
  random         – trie with per-predicate shuffled order
  canonical      – trie: EQ/IN → range → NE  (our proposal)

Workloads:
  diverse   – varied attributes, 25% have equality conditions (region/env)
  clustered – high equality-prefix sharing (region, env) + metric range
  mixed     – same attribute (latency) appears as equality in some preds
              and as range in others; tests canonical's per-condition advantage

Hardware, 3 repeated runs, mean ± std, avg |R| all reported.
"""

import json
import os
import platform
import random
import itertools
import statistics
import subprocess
import sys
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

from predicate_index.core import EQ, GTE, GT, IN, LT, LTE, NE, Condition
from predicate_index.trie import PredicateTrie

# ──────────────────────────────────────────────────────────────────────────────
# Operator helpers ($ prefix, as used in raw predicate dicts)
# ──────────────────────────────────────────────────────────────────────────────

_OPS_DOLLAR = {
    "$eq":  lambda a, b: a == b,
    "$ne":  lambda a, b: a != b,
    "$gt":  lambda a, b: a > b,
    "$gte": lambda a, b: a >= b,
    "$lt":  lambda a, b: a < b,
    "$lte": lambda a, b: a <= b,
    "$in":  lambda a, b: a in b,
}

# ──────────────────────────────────────────────────────────────────────────────
# Ordering-variant trie (same node code, different sort key)
# ──────────────────────────────────────────────────────────────────────────────

_OP_MAP = {"$eq": EQ, "$ne": NE, "$gt": GT, "$gte": GTE,
           "$lt": LT, "$lte": LTE, "$in": IN}

_CANON_ORDER   = {EQ: 0, IN: 0, GTE: 1, GT: 1, LTE: 1, LT: 1, NE: 2}
_RANGE_FIRST   = {EQ: 1, IN: 1, GTE: 0, GT: 0, LTE: 0, LT: 0, NE: 2}

# Gryphon-best attribute priority dicts.
# Clustered: equality attributes (env, region) placed first.
# Mixed: best of all 6 permutations of {region, latency, cpu}, determined by
# exhaustive enumeration — region > cpu > latency (see unified.py comments).
_GRYPHON_BEST_CLUSTERED = {"env": 0, "region": 1, "cpu": 2, "latency": 3, "mem": 4}
_GRYPHON_BEST_MIXED     = {"region": 0, "cpu": 1, "latency": 2}


def compute_freq_map(preds: list[dict]) -> dict:
    """
    Returns {(attr, tier): fraction_of_predicates} where tier is the
    _CANON_ORDER rank (0=EQ/IN, 1=range, 2=NE).  Used by canonical-freq.
    """
    counts: dict = defaultdict(int)
    n = len(preds)
    for p in preds:
        present = set()
        for attr, spec in p.items():
            if not isinstance(spec, dict):
                spec = {"$eq": spec}
            for dollar_op in spec:
                op = _OP_MAP.get(dollar_op, dollar_op)
                tier = _CANON_ORDER.get(op, 9)
                present.add((attr, tier))
        for key in present:
            counts[key] += 1
    return {k: v / n for k, v in counts.items()} if n else {}


class VariantTrie(PredicateTrie):
    """PredicateTrie with a pluggable sort key."""

    def __init__(self, ordering: str, attr_order: dict | None = None,
                 reverse_tiebreak: bool = False,
                 freq_map: dict | None = None,
                 sel_map: dict | None = None) -> None:
        super().__init__()
        self._ordering        = ordering
        self._attr_order      = attr_order or {}
        self._reverse_tiebreak = reverse_tiebreak
        self._freq_map        = freq_map or {}
        self._sel_map         = sel_map or {}

    def add(self, conditions: dict, mode: str = "and", metadata=None) -> int:
        pred_id = self._next_id
        self._next_id += 1

        parsed = []
        for attr, spec in conditions.items():
            if not isinstance(spec, dict):
                spec = {"$eq": spec}
            for dollar_op, val in spec.items():
                op = _OP_MAP.get(dollar_op, dollar_op)
                parsed.append(Condition(attr, op, val))

        from predicate_index.core import Predicate
        pred = Predicate(id=pred_id, conditions=parsed, mode=mode, metadata=metadata)
        self._predicates[pred_id] = pred

        if self._ordering == "canonical":
            # Alphabetical tie-break within each tier.
            # We need per-tier reversal support (reverse_tiebreak flag), so we
            # group by tier and sort each group separately — Python cannot negate
            # strings, so a single key= + reverse= would also flip tier order.
            tier_sorted = sorted(parsed,
                                 key=lambda c: _CANON_ORDER.get(c.operator, 9))
            sorted_conds = []
            for _t, grp in itertools.groupby(
                    tier_sorted,
                    key=lambda c: _CANON_ORDER.get(c.operator, 9)):
                g = list(grp)
                g.sort(key=lambda c: (c.attribute, c.operator),
                       reverse=self._reverse_tiebreak)
                sorted_conds.extend(g)
        elif self._ordering == "canonical-freq":
            # Frequency-based tie-break within each tier (descending).
            # Alphabetical attribute name as secondary tie-break for determinism.
            sorted_conds = sorted(
                parsed,
                key=lambda c: (
                    _CANON_ORDER.get(c.operator, 9),
                    -self._freq_map.get(
                        (c.attribute, _CANON_ORDER.get(c.operator, 9)), 0.0),
                    c.attribute,
                    c.operator,
                ),
            )
        elif self._ordering == "canonical-sel":
            sorted_conds = sorted(
                parsed,
                key=lambda c: (
                    _CANON_ORDER.get(c.operator, 9),
                    self._sel_map.get((c.attribute, c.operator), 1.0),
                    c.attribute,
                    c.operator,
                ),
            )
        elif self._ordering == "canonical-rev-EQ":
            # Reverse the tie-break only in the EQ/IN tier (tier 0).
            tier_sorted = sorted(parsed,
                                 key=lambda c: _CANON_ORDER.get(c.operator, 9))
            sorted_conds = []
            for t, grp in itertools.groupby(
                    tier_sorted,
                    key=lambda c: _CANON_ORDER.get(c.operator, 9)):
                g = list(grp)
                g.sort(key=lambda c: (c.attribute, c.operator), reverse=(t == 0))
                sorted_conds.extend(g)
        elif self._ordering == "canonical-rev-range":
            # Reverse the tie-break only in the range tier (tier 1).
            tier_sorted = sorted(parsed,
                                 key=lambda c: _CANON_ORDER.get(c.operator, 9))
            sorted_conds = []
            for t, grp in itertools.groupby(
                    tier_sorted,
                    key=lambda c: _CANON_ORDER.get(c.operator, 9)):
                g = list(grp)
                g.sort(key=lambda c: (c.attribute, c.operator), reverse=(t == 1))
                sorted_conds.extend(g)
        elif self._ordering == "range-first":
            sorted_conds = sorted(
                parsed,
                key=lambda c: (_RANGE_FIRST.get(c.operator, 9), c.attribute, c.operator),
            )
        elif self._ordering == "attr-alpha":
            sorted_conds = sorted(parsed, key=lambda c: (c.attribute, c.operator))
        elif self._ordering == "gryphon-best":
            sorted_conds = sorted(
                parsed,
                key=lambda c: (self._attr_order.get(c.attribute, 99), c.attribute, c.operator),
            )
        elif self._ordering == "random":
            sorted_conds = list(parsed)
            random.Random(pred_id).shuffle(sorted_conds)
        else:
            raise ValueError(f"Unknown ordering: {self._ordering}")

        self._sorted_cache[pred_id] = sorted_conds

        if mode == "or":
            for cond in sorted_conds:
                child = self._root.get_branch(cond.attribute).insert(
                    cond.operator, cond.value)
                child.terminals.add(pred_id)
        else:
            node = self._root
            for cond in sorted_conds:
                node = node.get_branch(cond.attribute).insert(
                    cond.operator, cond.value)
            node.terminals.add(pred_id)

        return pred_id

    def node_count(self) -> int:
        """Count non-root trie nodes."""
        seen: set[int] = set()
        stack = [self._root]
        while stack:
            node = stack.pop()
            nid = id(node)
            if nid in seen:
                continue
            seen.add(nid)
            for branch in node.branches.values():
                for child in branch.eq.values(): stack.append(child)
                for _, child in branch.in_sets: stack.append(child)
                for _, child in branch.gt: stack.append(child)
                for _, child in branch.gte: stack.append(child)
                for _, child in branch.lt: stack.append(child)
                for _, child in branch.lte: stack.append(child)
                for child in branch.ne.values(): stack.append(child)
        return len(seen) - 1  # subtract root


# ──────────────────────────────────────────────────────────────────────────────
# K-index counting baseline
# ──────────────────────────────────────────────────────────────────────────────

class KIndexCounting:
    def __init__(self) -> None:
        self._next_id = 0
        self._pred_k: dict[int, int] = {}
        self._eq  = defaultdict(lambda: defaultdict(set))
        self._ne  = defaultdict(lambda: defaultdict(set))
        self._ne_all = defaultdict(set)
        self._gt  = defaultdict(list)
        self._gte = defaultdict(list)
        self._lt  = defaultdict(list)
        self._lte = defaultdict(list)
        self._sorted: dict[str, dict] = defaultdict(
            lambda: {"gt": False, "gte": False, "lt": False, "lte": False})

    def add(self, conditions: dict, mode: str = "and", metadata=None) -> int:
        pid = self._next_id
        self._next_id += 1
        k = 0
        for attr, spec in conditions.items():
            if not isinstance(spec, dict):
                spec = {"$eq": spec}
            for op, val in spec.items():
                k += 1
                if op == "$eq":
                    self._eq[attr][val].add(pid)
                elif op == "$ne":
                    self._ne[attr][val].add(pid)
                    self._ne_all[attr].add(pid)
                elif op == "$gt":
                    self._gt[attr].append((val, pid))
                    self._sorted[attr]["gt"] = False
                elif op == "$gte":
                    self._gte[attr].append((val, pid))
                    self._sorted[attr]["gte"] = False
                elif op == "$lt":
                    self._lt[attr].append((val, pid))
                    self._sorted[attr]["lt"] = False
                elif op == "$lte":
                    self._lte[attr].append((val, pid))
                    self._sorted[attr]["lte"] = False
        self._pred_k[pid] = k
        return pid

    def _ensure_sorted(self, attr: str) -> None:
        s = self._sorted[attr]
        for key, lst in [("gt", self._gt[attr]), ("gte", self._gte[attr]),
                          ("lt", self._lt[attr]), ("lte", self._lte[attr])]:
            if not s[key]:
                lst.sort(key=lambda x: x[0])
                s[key] = True

    def match(self, event: dict) -> list[int]:
        counts: dict[int, int] = defaultdict(int)
        for attr, val in event.items():
            self._ensure_sorted(attr)
            for pid in self._eq[attr].get(val, ()):
                counts[pid] += 1
            for pid in self._ne_all.get(attr, ()):
                if pid not in self._ne[attr].get(val, ()):
                    counts[pid] += 1
            for entries, side in [(self._gt[attr], "gt"), (self._gte[attr], "gte"),
                                   (self._lt[attr], "lt"), (self._lte[attr], "lte")]:
                if not entries:
                    continue
                keys = [t for t, _ in entries]
                if side in ("gt", "gte"):
                    idx = bisect_left(keys, val) if side == "gt" else bisect_right(keys, val)
                    for i in range(idx):
                        counts[entries[i][1]] += 1
                else:
                    idx = bisect_right(keys, val) if side == "lt" else bisect_left(keys, val)
                    for i in range(idx, len(entries)):
                        counts[entries[i][1]] += 1
        return [pid for pid, cnt in counts.items() if cnt >= self._pred_k[pid]]


# ──────────────────────────────────────────────────────────────────────────────
# Workload generators  (use bench.py's generators verbatim for diverse/clustered)
# ──────────────────────────────────────────────────────────────────────────────

REGIONS = ["us-east", "us-west", "eu-west", "eu-east", "ap-south"]
ENVS    = ["production", "staging", "development"]
SEL_SAMPLE_SEED = 7
SEL_SAMPLE_SIZE = 1000


def generate_diverse(n: int) -> list[dict]:
    preds = []
    for _ in range(n):
        kind = random.choice(["cpu", "mem", "latency", "mixed"])
        if kind == "cpu":
            preds.append({"cpu": {"$gt": random.randint(50, 95)}})
        elif kind == "mem":
            preds.append({"mem": {"$gt": random.randint(40, 90)}})
        elif kind == "latency":
            lo = random.randint(100, 1000)
            preds.append({"latency": {"$gte": lo, "$lt": lo + random.randint(100, 2000)}})
        else:
            preds.append({"cpu":    {"$gt": random.randint(50, 95)},
                          "region": random.choice(REGIONS),
                          "env":    random.choice(ENVS)})
    return preds


def generate_clustered(n: int) -> list[dict]:
    preds = []
    for _ in range(n):
        pred: dict = {}
        if random.random() < 0.8:
            pred["region"] = random.choice(REGIONS)
        if random.random() < 0.6:
            pred["env"] = random.choice(ENVS)
        metric = random.choice(["cpu", "mem", "latency"])
        if metric == "latency":
            lo = random.randint(100, 1000)
            pred["latency"] = {"$gte": lo, "$lt": lo + random.randint(100, 2000)}
        else:
            pred[metric] = {"$gt": random.randint(50, 95)}
        preds.append(pred)
    return preds


def generate_mixed(n: int) -> list[dict]:
    """
    Mixed-operator workload: the 'latency' attribute appears as
    equality ($eq: 0, heartbeat check) in some predicates and as a
    range ($gt: threshold) in others.  This is the workload where
    canonical ordering has a structural advantage over any fixed
    attribute order: for equality-latency predicates it places the
    equality branch at depth 1 (visiting ≤1 child), while a
    fixed alphabetical order would place cpu (range) at depth 1
    (visiting ~T_R/2 children).
    """
    preds = []
    for _ in range(n):
        roll = random.random()
        if roll < 0.30:
            # latency as equality (heartbeat / zero-latency check)
            preds.append({"latency": 0,
                          "cpu": {"$gt": random.randint(50, 95)}})
        elif roll < 0.55:
            # latency as range
            preds.append({"latency": {"$gt": random.randint(100, 2000)},
                          "cpu": {"$gt": random.randint(50, 95)}})
        elif roll < 0.75:
            # region equality + latency equality
            preds.append({"region":  random.choice(REGIONS),
                          "latency": 0})
        else:
            # region equality + latency range
            preds.append({"region":  random.choice(REGIONS),
                          "latency": {"$gt": random.randint(100, 2000)}})
    return preds


def generate_events(n: int) -> list[dict]:
    return [
        {
            "cpu":     random.randint(0, 100),
            "mem":     random.randint(0, 100),
            "latency": random.randint(0, 5000),
            "region":  random.choice(REGIONS),
            "env":     random.choice(ENVS),
        }
        for _ in range(n)
    ]


def generate_selectivity_sample() -> list[dict]:
    state = random.getstate()
    try:
        random.seed(SEL_SAMPLE_SEED)
        return generate_events(SEL_SAMPLE_SIZE)
    finally:
        random.setstate(state)


def estimate_pass_rates(
        preds: list[dict], sample_events: list[dict]) -> dict[tuple[str, str], float]:
    condition_values: dict[tuple[str, str], list] = defaultdict(list)
    for pred in preds:
        for attr, spec in pred.items():
            if not isinstance(spec, dict):
                spec = {"$eq": spec}
            for dollar_op, value in spec.items():
                internal_op = _OP_MAP.get(dollar_op, dollar_op)
                condition_values[(attr, internal_op)].append(value)

    values_by_attr: dict[str, list] = defaultdict(list)
    for event in sample_events:
        for attr, value in event.items():
            values_by_attr[attr].append(value)
    sorted_by_attr = {
        attr: sorted(values) for attr, values in values_by_attr.items()
    }
    counts_by_attr = {
        attr: Counter(values) for attr, values in values_by_attr.items()
    }
    sample_size = len(sample_events)

    def condition_fraction(attr: str, operator: str, value) -> float:
        ordered = sorted_by_attr.get(attr, [])
        counts = counts_by_attr.get(attr, {})
        present_count = len(ordered)
        if not sample_size:
            return 0.0
        if operator == EQ:
            matched = counts.get(value, 0)
        elif operator == NE:
            matched = present_count - counts.get(value, 0)
        elif operator == GT:
            matched = present_count - bisect_right(ordered, value)
        elif operator == GTE:
            matched = present_count - bisect_left(ordered, value)
        elif operator == LT:
            matched = bisect_left(ordered, value)
        elif operator == LTE:
            matched = bisect_right(ordered, value)
        elif operator == IN:
            members = set(value)
            matched = sum(
                count for sample_value, count in counts.items()
                if sample_value in members
            )
        elif operator in ("$nin", "nin"):
            members = set(value)
            matched = present_count - sum(
                count for sample_value, count in counts.items()
                if sample_value in members
            )
        else:
            dollar_op = next(
                (key for key, internal in _OP_MAP.items()
                 if internal == operator),
                operator,
            )
            predicate = _OPS_DOLLAR[dollar_op]
            matched = sum(
                1 for event in sample_events
                if attr in event and predicate(event[attr], value)
            )
        return matched / sample_size

    return {
        key: sum(condition_fraction(key[0], key[1], value) for value in values)
        / len(values)
        for key, values in condition_values.items()
    }


def selectivity_map_for_json(sel_map: dict[tuple[str, str], float]) -> dict:
    result: dict[str, dict[str, float]] = {}
    for (attr, operator), fraction in sel_map.items():
        result.setdefault(attr, {})[operator.removeprefix("$")] = fraction
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Benchmark runner
# ──────────────────────────────────────────────────────────────────────────────

def count_nodes_visited(trie, events: list[dict]) -> float:
    """nodes entered by Traverse, including root"""
    def traverse_count(node, event: dict) -> int:
        count = 1
        for attr, branch in node.branches.items():
            if attr in event:
                count += sum(
                    traverse_count(child, event)
                    for child in branch.find_matching(event[attr])
                )
        return count

    if not events:
        return 0.0
    return sum(traverse_count(trie._root, event) for event in events) / len(events)


def interleaved_timing(methods: list[tuple], events: list[dict],
                       n_runs: int = 10) -> dict:
    """
    Run all (name, idx) pairs in a shuffled order each repetition.
    Returns {name: (median_ms, stdev_ms)} where idx is already built.
    Shuffling within each run reduces thermal/cache bias between methods.
    """
    all_times: dict = defaultdict(list)
    for _ in range(n_runs):
        order = list(range(len(methods)))
        random.shuffle(order)
        for i in order:
            name, idx = methods[i]
            t0 = time.perf_counter()
            for e in events:
                idx.match(e)
            all_times[name].append((time.perf_counter() - t0) * 1000)
    return {
        name: (statistics.median(times),
               statistics.stdev(times) if len(times) > 1 else 0.0)
        for name, times in all_times.items()
    }


def brute_force_run(preds, events, n_runs=3):
    raw = []
    for p in preds:
        flat = []
        for attr, spec in p.items():
            if not isinstance(spec, dict):
                spec = {"$eq": spec}
            for op, val in spec.items():
                flat.append((attr, op, val))
        raw.append(flat)

    def match_one(event):
        res = []
        for pid, conds in enumerate(raw):
            if all(attr in event and _OPS_DOLLAR[op](event[attr], val)
                   for attr, op, val in conds):
                res.append(pid)
        return res

    times = []
    all_results = None
    for run_i in range(n_runs):
        t0 = time.perf_counter()
        results = [match_one(e) for e in events]
        times.append((time.perf_counter() - t0) * 1000)
        if run_i == 0:
            all_results = results

    return (statistics.mean(times),
            statistics.stdev(times) if n_runs > 1 else 0.0,
            all_results)


def run_workload(workload: str, n: int, n_events: int = 1000, n_runs: int = 10,
                 return_sel_map: bool = False):
    gen_fn = {"diverse": generate_diverse,
              "clustered": generate_clustered,
              "mixed": generate_mixed}[workload]

    random.seed(42)
    preds = gen_fn(n)
    random.seed(99)
    events = generate_events(n_events)
    sel_sample = generate_selectivity_sample()
    sel_map = estimate_pass_rates(preds, sel_sample)

    # ── Brute force (separate; too slow to interleave at N=50k) ────
    bf_times = []
    bf_results = None
    raw = []
    for p in preds:
        flat = []
        for attr, spec in p.items():
            if not isinstance(spec, dict):
                spec = {"$eq": spec}
            for op, val in spec.items():
                flat.append((attr, op, val))
        raw.append(flat)

    def match_one_bf(event):
        return [pid for pid, conds in enumerate(raw)
                if all(attr in event and _OPS_DOLLAR[op](event[attr], val)
                       for attr, op, val in conds)]

    for run_i in range(n_runs):
        t0 = time.perf_counter()
        results = [match_one_bf(e) for e in events]
        bf_times.append((time.perf_counter() - t0) * 1000)
        if run_i == 0:
            bf_results = results

    bf_ms  = statistics.median(bf_times)
    bf_std = statistics.stdev(bf_times) if n_runs > 1 else 0.0
    avg_R  = sum(len(r) for r in bf_results) / n_events
    total_conds = sum(len(conditions) for conditions in raw)
    kbar = total_conds / len(raw) if raw else 0.0

    # ── All index methods ──────────────────────────────────────────
    attr_order = (_GRYPHON_BEST_CLUSTERED if workload == "clustered"
                  else _GRYPHON_BEST_MIXED)
    freq_map = compute_freq_map(preds)

    methods = [
        ("k-index",        KIndexCounting()),
        ("gryphon-alpha",  VariantTrie("attr-alpha")),
        ("gryphon-best",   VariantTrie("gryphon-best", attr_order)),
        ("range-first",    VariantTrie("range-first")),
        ("random",         VariantTrie("random")),
        ("canonical",      VariantTrie("canonical")),
        ("canonical-rev",  VariantTrie("canonical", reverse_tiebreak=True)),
        ("canonical-freq", VariantTrie("canonical-freq", freq_map=freq_map)),
        ("canonical-sel",  VariantTrie("canonical-sel", sel_map=sel_map)),
    ]

    # ── Build phase ────────────────────────────────────────────────
    for _, idx in methods:
        for p in preds:
            idx.add(p)

    # ── Correctness check ──────────────────────────────────────────
    for check_name, check_ordering, check_kwargs in [
        ("canonical",      "canonical",      {}),
        ("canonical-freq", "canonical-freq", {"freq_map": freq_map}),
        ("canonical-sel",  "canonical-sel",  {"sel_map": sel_map}),
    ]:
        chk_idx = VariantTrie(check_ordering, **check_kwargs)
        for p in preds:
            chk_idx.add(p)
        mismatches = sum(
            1 for i, e in enumerate(events)
            if sorted(chk_idx.match(e)) != sorted(bf_results[i])
        )
        assert mismatches == 0, f"{check_name}: {mismatches} mismatches"

    # ── Deterministic: nodes visited per event ─────────────────────
    visited: dict[str, float] = {}
    for name, idx in methods:
        if hasattr(idx, '_root'):
            visited[name] = count_nodes_visited(idx, events)

    # ── Node counts ────────────────────────────────────────────────
    node_counts: dict[str, int] = {}
    for name, idx in methods:
        if hasattr(idx, 'node_count'):
            node_counts[name] = idx.node_count()

    # ── Interleaved timing (median over n_runs shuffled repetitions) ─
    timing = interleaved_timing(methods, events, n_runs)

    methods_result = {}
    for name, _ in methods:
        median_ms, stdev_ms = timing[name]
        result = {
            "median_ms": median_ms,
            "stdev_ms": stdev_ms,
            "speedup": bf_ms / median_ms if median_ms > 0 else 0.0,
        }
        if name in node_counts:
            result["nodes"] = node_counts[name]
            result["visited"] = visited[name]
        methods_result[name] = result

    share = (1 - node_counts["canonical"] / total_conds
             if total_conds else 0.0)
    workload_result = {
        "bf_ms": bf_ms,
        "bf_std": bf_std,
        "bf_us_per_event": bf_ms * 1000 / n_events,
        "avg_R": avg_R,
        "kbar": kbar,
        "total_conds": total_conds,
        "share": share,
        "methods": methods_result,
    }

    # ── Print ──────────────────────────────────────────────────────
    W = 20
    print(f"\n  [{workload}]  N={n:,}  events={n_events}  "
          f"avg|R|={avg_R:.0f}  runs={n_runs}  correctness=OK")
    print(f"  {'─'*W} {'Match (ms±σ)':>16}  {'Speedup':>8}  "
          f"{'Visited/ev':>10}  {'Nodes':>8}")
    print(f"  {'brute-force':<{W}} "
          f"{bf_ms:>8.1f}±{bf_std:>4.1f}ms  {'1.0×':>8}  "
          f"{'—':>10}  {'—':>8}  ({bf_ms*1000/n_events:.0f}µs/event)")
    for name, idx in methods:
        m, s = timing[name]
        sp = methods_result[name]["speedup"]
        vis_str = f"{visited[name]:.1f}" if name in visited else "—"
        nc_str  = f"{node_counts[name]:,}" if name in node_counts else "—"
        print(f"  {name:<{W}} {m:>8.1f}±{s:>4.1f}ms  {sp:>7.1f}×  "
              f"{vis_str:>10}  {nc_str:>8}")

    if return_sel_map:
        return workload_result, sel_map
    return workload_result


def run_renaming_robustness(n: int = 50_000, n_events: int = 1000, n_runs: int = 10):
    """
    Show that canonical-freq is robust to attribute renaming.
    Rename latency → alatency and run both canonical (alphabetical) and
    canonical-freq on the mixed workload.
    """
    print(f"\n{'━'*72}")
    print(f"  ROBUSTNESS: attribute renaming  (mixed, N={n:,})")
    print(f"{'━'*72}")

    def rename(preds, old, new):
        out = []
        for p in preds:
            renamed = {}
            for k, v in p.items():
                renamed[new if k == old else k] = v
            out.append(renamed)
        return out

    def rename_events(evts, old, new):
        return [{(new if k == old else k): v for k, v in e.items()}
                for e in evts]

    W = 20
    results = {}
    for alias in ["latency", "alatency", "zlatency"]:
        random.seed(42)
        preds_orig = generate_mixed(n)
        preds = rename(preds_orig, "latency", alias)
        random.seed(99)
        events_orig = generate_events(n_events)
        events = rename_events(events_orig, "latency", alias)
        sel_sample_orig = generate_selectivity_sample()
        sel_sample = rename_events(sel_sample_orig, "latency", alias)
        sel_map = estimate_pass_rates(preds, sel_sample)

        bf_times = []
        raw = []
        for p in preds:
            flat = [(attr, op, val)
                    for attr, spec in p.items()
                    for op, val in (spec.items() if isinstance(spec, dict)
                                   else {"$eq": spec}.items())]
            raw.append(flat)
        for _ in range(n_runs):
            t0 = time.perf_counter()
            for e in events:
                [pid for pid, c in enumerate(raw)
                 if all(a in e and _OPS_DOLLAR[op](e[a], v) for a, op, v in c)]
            bf_times.append((time.perf_counter() - t0) * 1000)
        bf_ms = statistics.median(bf_times)
        bf_std = statistics.stdev(bf_times) if n_runs > 1 else 0.0

        freq_map = compute_freq_map(preds)
        methods = [
            ("canonical",      VariantTrie("canonical")),
            ("canonical-freq", VariantTrie("canonical-freq", freq_map=freq_map)),
            ("canonical-sel",  VariantTrie("canonical-sel", sel_map=sel_map)),
            ("gryphon-best",   VariantTrie("gryphon-best",
                                           {k if k != "latency" else alias: v
                                            for k, v in _GRYPHON_BEST_MIXED.items()})),
        ]
        for _, idx in methods:
            for p in preds:
                idx.add(p)
        timing = interleaved_timing(methods, events, n_runs)

        method_results = {}
        print(f"\n  attr alias='{alias}'  brute(median)={bf_ms:.0f}ms")
        print(f"  {'─'*W} {'Match (ms±σ)':>16}  {'Speedup':>8}  "
              f"{'Visited/ev':>10}  {'Nodes':>8}")
        for name, idx in methods:
            m, s = timing[name]
            sp = bf_ms / m if m > 0 else float("inf")
            visited = count_nodes_visited(idx, events)
            nodes = idx.node_count()
            method_results[name] = {
                "median_ms": m,
                "stdev_ms": s,
                "speedup": sp,
                "visited": visited,
                "nodes": nodes,
            }
            print(f"  {name:<{W}} {m:>8.1f}±{s:>4.1f}ms  "
                  f"{sp:>7.1f}×  {visited:>10.1f}  {nodes:>8,}")
        results[alias] = {
            "bf_ms": bf_ms,
            "bf_std": bf_std,
            "methods": method_results,
        }
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Hardware info
# ──────────────────────────────────────────────────────────────────────────────

def hardware_info() -> dict:
    cpu = platform.processor() or "unknown"
    try:
        if platform.system() == "Darwin":
            cpu = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL).decode().strip()
        elif platform.system() == "Linux":
            import re
            with open("/proc/cpuinfo") as f:
                m = re.search(r"model name\s+:\s+(.+)", f.read())
            cpu = m.group(1).strip() if m else "unknown"
    except Exception:
        pass
    return {
        "python": sys.version.split()[0],
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu": cpu,
    }


def print_hardware(info: dict) -> None:
    print("\n  Hardware / environment")
    print(f"  Python  : {info['python']}")
    print(f"  OS      : {info['os']}")
    print(f"  Machine : {info['machine']}")
    print(f"  CPU     : {info['cpu']}")


def git_commit_hash() -> str | None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_split_tier_diagnostic(n: int = 50_000, n_events: int = 1000, n_runs: int = 10):
    """
    Identify which tier's tie-break ordering drives performance on the
    mixed workload by reversing the alphabetical tie-break in one tier
    at a time.  See §6.2 of the paper.
    """
    print(f"\n{'━'*72}")
    print("  SPLIT-TIER DIAGNOSTIC: which tier drives the mixed speedup?")
    print(f"  (mixed, N={n:,})")
    print(f"{'━'*72}")

    random.seed(42)
    preds = generate_mixed(n)
    random.seed(99)
    events = generate_events(n_events)
    sel_sample = generate_selectivity_sample()
    sel_map = estimate_pass_rates(preds, sel_sample)

    bf_times = []
    raw = []
    for p in preds:
        flat = [(attr, op, val)
                for attr, spec in p.items()
                for op, val in (spec.items() if isinstance(spec, dict)
                               else {"$eq": spec}.items())]
        raw.append(flat)
    for _ in range(n_runs):
        t0 = time.perf_counter()
        for e in events:
            [pid for pid, c in enumerate(raw)
                 if all(a in e and _OPS_DOLLAR[op](e[a], v) for a, op, v in c)]
        bf_times.append((time.perf_counter() - t0) * 1000)
    bf_ms = statistics.median(bf_times)
    bf_std = statistics.stdev(bf_times) if n_runs > 1 else 0.0

    freq_map = compute_freq_map(preds)

    methods = [
        ("canonical",          VariantTrie("canonical")),
        ("canonical-rev-both", VariantTrie("canonical", reverse_tiebreak=True)),
        ("canonical-rev-EQ",   VariantTrie("canonical-rev-EQ")),
        ("canonical-rev-range",VariantTrie("canonical-rev-range")),
        ("canonical-freq",     VariantTrie("canonical-freq", freq_map=freq_map)),
        ("canonical-sel",      VariantTrie("canonical-sel", sel_map=sel_map)),
    ]
    for _, idx in methods:
        for p in preds:
            idx.add(p)

    timing = interleaved_timing(methods, events, n_runs)
    canonical_sorted = methods[0][1]._sorted_cache
    variants = {}

    W = 22
    print(f"\n  brute-force (median) {bf_ms:.0f}ms  ({bf_ms*1000/n_events:.0f}µs/event)")
    print(f"  {'─'*W} {'Match (ms±σ)':>16}  {'Speedup':>8}  "
          f"{'Visited/ev':>10}  {'Nodes':>8}  {'Reordered':>10}")
    for name, idx in methods:
        m, s = timing[name]
        sp = bf_ms / m if m > 0 else float("inf")
        visited = count_nodes_visited(idx, events)
        nodes = idx.node_count()
        reordered = sum(
            canonical_sorted[pid] != idx._sorted_cache[pid]
            for pid in canonical_sorted
        )
        variants[name] = {
            "median_ms": m,
            "stdev_ms": s,
            "speedup": sp,
            "visited": visited,
            "nodes": nodes,
            "reordered": reordered,
        }
        print(f"  {name:<{W}} {m:>8.1f}±{s:>4.1f}ms  "
              f"{sp:>7.1f}×  {visited:>10.1f}  {nodes:>8,}  {reordered:>10,}")

    return {
        "bf_ms": bf_ms,
        "bf_std": bf_std,
        "variants": variants,
        "freq_map": freq_map,
    }


def structural_split(workload: str, n: int = 50_000,
                     n_events: int = 1000) -> dict:
    gen_fn = {"diverse": generate_diverse,
              "clustered": generate_clustered,
              "mixed": generate_mixed}[workload]
    random.seed(42)
    preds = gen_fn(n)
    random.seed(99)
    events = generate_events(n_events)
    sel_sample = generate_selectivity_sample()
    sel_map = estimate_pass_rates(preds, sel_sample)
    freq_map = compute_freq_map(preds)

    methods = [
        ("canonical",          VariantTrie("canonical")),
        ("canonical-rev-both", VariantTrie("canonical", reverse_tiebreak=True)),
        ("canonical-rev-EQ",   VariantTrie("canonical-rev-EQ")),
        ("canonical-rev-range",VariantTrie("canonical-rev-range")),
        ("canonical-freq",     VariantTrie("canonical-freq", freq_map=freq_map)),
        ("canonical-sel",      VariantTrie("canonical-sel", sel_map=sel_map)),
    ]
    for _, trie in methods:
        for pred in preds:
            trie.add(pred)

    canonical_sorted = methods[0][1]._sorted_cache
    results = {}
    for name, trie in methods:
        results[name] = {
            "nodes": trie.node_count(),
            "visited": count_nodes_visited(trie, events),
            "reordered": sum(
                canonical_sorted[pid] != trie._sorted_cache[pid]
                for pid in canonical_sorted
            ),
        }
    return results


def brute_force_pass_rates(preds: list[dict], events: list[dict]) -> dict:
    condition_values: dict[tuple[str, str], list] = defaultdict(list)
    for pred in preds:
        for attr, spec in pred.items():
            if not isinstance(spec, dict):
                spec = {"$eq": spec}
            for dollar_op, value in spec.items():
                condition_values[(attr, dollar_op)].append(value)

    results = {}
    for (attr, dollar_op), values in condition_values.items():
        pairs = len(values) * len(events)
        satisfied = sum(
            1
            for value in values
            for event in events
            if attr in event and _OPS_DOLLAR[dollar_op](event[attr], value)
        )
        results.setdefault(attr, {})[dollar_op.removeprefix("$")] = (
                satisfied / pairs if pairs else 0.0
        )
    return results


def condition_pass_rates(workload: str, n: int = 50_000,
                         n_events: int = 1000) -> dict:
    gen_fn = {"diverse": generate_diverse,
              "clustered": generate_clustered,
              "mixed": generate_mixed}[workload]
    random.seed(42)
    preds = gen_fn(n)
    random.seed(99)
    events = generate_events(n_events)
    return brute_force_pass_rates(preds, events)


def fixed_order_enumeration(n: int = 50_000,
                            n_events: int = 1000) -> dict:
    random.seed(42)
    preds = generate_mixed(n)
    random.seed(99)
    events = generate_events(n_events)

    results = {}
    for permutation in itertools.permutations(("region", "cpu", "latency")):
        attr_order = {attr: i for i, attr in enumerate(permutation)}
        trie = VariantTrie("gryphon-best", attr_order)
        for pred in preds:
            trie.add(pred)
        results["-".join(permutation)] = {
            "nodes": trie.node_count(),
            "visited": count_nodes_visited(trie, events),
        }
    return results


# ──────────────────────────────────────────────────────────────────────────────
# LaTeX table generation
# ──────────────────────────────────────────────────────────────────────────────

def latex_int(value: float | int) -> str:
    return f"{int(round(value)):,}".replace(",", "{,}")


def latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def freq_for_json(freq_map: dict) -> dict:
    tier_names = {0: "eq", 1: "range", 2: "ne", 9: "other"}
    result = {}
    for (attr, tier), fraction in sorted(freq_map.items()):
        result.setdefault(attr, {})[tier_names.get(tier, str(tier))] = fraction
    return result


def write_tex_file(outdir: str, filename: str, lines: list[str]) -> None:
    with open(os.path.join(outdir, filename), "w", encoding="utf-8") as output:
        output.write("% AUTO-GENERATED by unified.py — do not edit manually\n")
        output.write("\n".join(lines) + "\n")


def generate_latex_tables(results: dict, outdir: str = "benchmarks/results") -> None:
    os.makedirs(outdir, exist_ok=True)
    workloads = ["diverse", "clustered", "mixed"]
    sizes = [1_000, 10_000, 50_000]
    methods_t1 = ["k-index", "gryphon-alpha", "gryphon-best",
                  "range-first", "random", "canonical", "canonical-freq",
                  "canonical-sel"]

    t1_lines = []
    for workload_index, wl in enumerate(workloads):
        bf_us = int(round(results["workloads"][wl]["1000"]["bf_us_per_event"]))
        label = (f"\\multirow{{3}}{{*}}{{\\makecell[l]{{{wl.capitalize()}\\\\"
                 f"({bf_us}\\,\\textmu s/ev\\,@\\,1k)}}}}")
        for i, n in enumerate(sizes):
            workload_result = results["workloads"][wl][str(n)]
            row = label if i == 0 else ""
            row += f" & {latex_int(n)} & {latex_int(workload_result['avg_R'])}"
            for method in methods_t1:
                speedup = workload_result["methods"][method]["speedup"]
                if method == "canonical-freq":
                    row += f" & \\textbf{{{speedup:.1f}$\\times$}}"
                else:
                    row += f" & {speedup:.1f}$\\times$"
            t1_lines.append(row + r" \\")
        if workload_index < len(workloads) - 1:
            t1_lines.append(r"\midrule")
    write_tex_file(outdir, "table1_rows.tex", t1_lines)

    t3_lines = []
    node_methods = [
        "canonical", "canonical-freq", "canonical-rev", "gryphon-best",
        "canonical-sel",
    ]
    for workload_index, wl in enumerate(workloads):
        for i, n in enumerate(sizes):
            workload_result = results["workloads"][wl][str(n)]
            first = f"\\multirow{{3}}{{*}}{{{wl.capitalize()}}}" if i == 0 else ""
            row = (f"{first} & {latex_int(n)} & {workload_result['kbar']:.2f} "
                   f"& {int(round(workload_result['share'] * 100))}\\%")
            for method in node_methods:
                row += f" & {latex_int(workload_result['methods'][method]['nodes'])}"
            for method in node_methods:
                row += f" & {latex_int(workload_result['methods'][method]['visited'])}"
            t3_lines.append(row + r" \\")
        if workload_index < len(workloads) - 1:
            t3_lines.append(r"\midrule")
    write_tex_file(outdir, "table3_rows.tex", t3_lines)

    rename_lines = []
    for method, label in [
        ("canonical", "Canonical (alphabetical)"),
        ("canonical-freq", "Canonical-freq"),
        ("canonical-sel", "Canonical-sel"),
        ("gryphon-best", "Gryphon-best (fixed)"),
    ]:
        row = [label]
        for alias in ["latency", "alatency"]:
            metrics = results["renaming"][alias]["methods"][method]
            row.extend([
                f"{metrics['speedup']:.1f}$\\times$",
                latex_int(metrics["visited"]),
            ])
        rename_lines.append(" & ".join(row) + r" \\")
    write_tex_file(outdir, "table_renaming_rows.tex", rename_lines)

    split_lines = []
    split_names = [
        "canonical",
        "canonical-rev-both",
        "canonical-rev-EQ",
        "canonical-rev-range",
        "canonical-freq",
        "canonical-sel",
    ]
    for name in split_names:
        metrics = results["split_tier"]["variants"][name]
        split_lines.append(
            f"{name} & {metrics['speedup']:.1f}$\\times$ "
            f"& {latex_int(metrics['visited'])} & {latex_int(metrics['nodes'])} "
            f"& {latex_int(metrics['reordered'])} " + r"\\"
        )
    write_tex_file(outdir, "table_splittier_rows.tex", split_lines)

    structural_lines = []
    structural_names = [
        ("canonical", "Canonical"),
        ("canonical-rev-both", r"Rev.\ both tiers"),
        ("canonical-rev-EQ", r"Rev.\ EQ tier only"),
        ("canonical-rev-range", r"Rev.\ range tier only"),
        ("canonical-freq", "Canonical-freq"),
        ("canonical-sel", "Canonical-sel"),
    ]
    for variant, label in structural_names:
        row = [label]
        for wl in workloads:
            metrics = results["split_structural"][wl][variant]
            row.extend([
                latex_int(metrics["nodes"]),
                latex_int(metrics["visited"]),
            ])
        structural_lines.append(" & ".join(row) + r" \\")
    write_tex_file(
        outdir, "table_splittier_struct_rows.tex", structural_lines)

    enum_results = results["enumeration"]["mixed"]
    enum_lines = []
    for permutation, metrics in sorted(
            enum_results.items(), key=lambda item: item[1]["visited"]):
        label = " $<$ ".join(
            f"\\texttt{{{attr}}}" for attr in permutation.split("-"))
        enum_lines.append(
            f"{label} & {latex_int(metrics['nodes'])} "
            f"& {latex_int(metrics['visited'])} " + r"\\"
        )
    write_tex_file(outdir, "table_enum_rows.tex", enum_lines)

    macro_lines = [
        r"\makeatletter",
        r"\providecommand{\R}[1]{\ifcsname r@#1\endcsname\csname r@#1\endcsname\else\PackageError{results}{Unknown result key #1}{}\fi}",
        r"\makeatother",
    ]

    def add_macro(key: str, value: str) -> None:
        macro_lines.append(
            f"\\expandafter\\def\\csname r@{key}\\endcsname{{{value}}}"
        )

    for wl in workloads:
        for n in sizes:
            workload_result = results["workloads"][wl][str(n)]
            prefix = f"{wl}/{n}"
            for method, metrics in workload_result["methods"].items():
                add_macro(f"{prefix}/{method}/speedup", f"{metrics['speedup']:.1f}")
                if "visited" in metrics:
                    add_macro(f"{prefix}/{method}/visited", latex_int(metrics["visited"]))
                    add_macro(f"{prefix}/{method}/nodes", latex_int(metrics["nodes"]))
            add_macro(f"{prefix}/bf-us", latex_int(workload_result["bf_us_per_event"]))
            add_macro(f"{prefix}/avgR", latex_int(workload_result["avg_R"]))
            add_macro(f"{prefix}/kbar", f"{workload_result['kbar']:.2f}")
            add_macro(f"{prefix}/share", str(int(round(workload_result["share"] * 100))))

    for alias, alias_result in results["renaming"].items():
        for method, metrics in alias_result["methods"].items():
            prefix = f"rename/{alias}/{method}"
            add_macro(f"{prefix}/speedup", f"{metrics['speedup']:.1f}")
            add_macro(f"{prefix}/visited", latex_int(metrics["visited"]))
            add_macro(f"{prefix}/nodes", latex_int(metrics["nodes"]))

    for variant, metrics in results["split_tier"]["variants"].items():
        prefix = f"split/{variant}"
        add_macro(f"{prefix}/speedup", f"{metrics['speedup']:.1f}")
        add_macro(f"{prefix}/visited", latex_int(metrics["visited"]))
        add_macro(f"{prefix}/nodes", latex_int(metrics["nodes"]))
        add_macro(f"{prefix}/reordered", latex_int(metrics["reordered"]))

    for wl, variants in results["split_structural"].items():
        for variant, metrics in variants.items():
            prefix = f"splitS/{wl}/{variant}"
            add_macro(f"{prefix}/visited", latex_int(metrics["visited"]))
            add_macro(f"{prefix}/nodes", latex_int(metrics["nodes"]))
            add_macro(f"{prefix}/reordered", latex_int(metrics["reordered"]))

    for wl, attrs in results["pass_rates"].items():
        for attr, operators in attrs.items():
            for op, fraction in operators.items():
                add_macro(
                    f"pass/{wl}/{attr}/{op}", f"{fraction * 100:.1f}")

    for wl, attrs in results["sel"].items():
        for attr, operators in attrs.items():
            for op, fraction in operators.items():
                add_macro(f"sel/{wl}/{attr}/{op}", f"{fraction * 100:.1f}")

    for permutation, metrics in results["enumeration"]["mixed"].items():
        prefix = f"enum/{permutation}"
        add_macro(f"{prefix}/nodes", latex_int(metrics["nodes"]))
        add_macro(f"{prefix}/visited", latex_int(metrics["visited"]))
    best_permutation = min(
        results["enumeration"]["mixed"].items(),
        key=lambda item: item[1]["visited"],
    )[0]
    add_macro("enum/best", best_permutation)

    for attr, tiers in results["freq"].items():
        for tier, fraction in tiers.items():
            add_macro(f"freq/{attr}/{tier}", f"{fraction * 100:.1f}")
    for key in ["python", "cpu", "os"]:
        add_macro(f"hw/{key}", latex_escape(results["hardware"][key]))
    add_macro("meta/selseed", str(results["sel_sample_seed"]))
    add_macro("meta/selsize", latex_int(results["sel_sample_size"]))

    write_tex_file(outdir, "results_macros.tex", macro_lines)
    print(f"\n  [LaTeX files written to {outdir}]")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def run_benchmarks(n_runs: int = 10, n_events: int = 1000) -> dict:
    hardware = hardware_info()
    print("=" * 72)
    print("  Unified Benchmark — PredicateTrie")
    print("=" * 72)
    print_hardware(hardware)

    all_results = {
        "hardware": hardware,
        "seeds": {"predicates": 42, "events": 99},
        "sel_sample_seed": SEL_SAMPLE_SEED,
        "sel_sample_size": SEL_SAMPLE_SIZE,
        "n_runs": n_runs,
        "n_events": n_events,
        "git_commit": git_commit_hash(),
        "workloads": {},
        "renaming": {},
        "split_tier": {},
        "split_structural": {},
        "pass_rates": {},
        "sel": {},
        "enumeration": {},
        "freq": {},
    }

    for workload in ["diverse", "clustered", "mixed"]:
        print(f"\n{'━'*72}")
        print(f"  WORKLOAD: {workload.upper()}")
        print(f"{'━'*72}")
        all_results["workloads"][workload] = {}
        for n in [1_000, 10_000, 50_000]:
            if n == 50_000:
                workload_result, sel_map = run_workload(
                    workload, n, n_events, n_runs, return_sel_map=True)
                all_results["sel"][workload] = selectivity_map_for_json(sel_map)
            else:
                workload_result = run_workload(
                    workload, n, n_events, n_runs)
            all_results["workloads"][workload][str(n)] = workload_result
        all_results["split_structural"][workload] = structural_split(
            workload, n=50_000, n_events=n_events)
        all_results["pass_rates"][workload] = condition_pass_rates(
            workload, n=50_000, n_events=n_events)

    all_results["enumeration"]["mixed"] = fixed_order_enumeration(
        n=50_000, n_events=n_events)
    all_results["renaming"] = run_renaming_robustness(
        n=50_000, n_events=n_events, n_runs=n_runs)
    split_results = run_split_tier_diagnostic(
        n=50_000, n_events=n_events, n_runs=n_runs)
    all_results["freq"] = freq_for_json(split_results.pop("freq_map"))
    all_results["split_tier"] = split_results
    return all_results


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run or export PredicateTrie benchmarks")
    parser.add_argument("--outdir", default="benchmarks/results")
    input_mode = parser.add_mutually_exclusive_group()
    input_mode.add_argument(
        "--from-json",
        metavar="PATH",
        help="regenerate LaTeX tables and macros from an existing results.json",
    )
    input_mode.add_argument(
        "--augment-structural",
        metavar="PATH",
        help="add untimed structural diagnostics, pass rates, and enumeration to an existing results.json",
    )
    args = parser.parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)

    if args.augment_structural:
        with open(args.augment_structural, encoding="utf-8") as source:
            results = json.load(source)
        n_events = results.get("n_events", 1000)
        results["split_structural"] = {}
        results["pass_rates"] = {}
        for workload in ("diverse", "clustered", "mixed"):
            results["split_structural"][workload] = structural_split(
                workload, n=50_000, n_events=n_events)
            results["pass_rates"][workload] = condition_pass_rates(
                workload, n=50_000, n_events=n_events)
        results["enumeration"] = {
            "mixed": fixed_order_enumeration(n=50_000, n_events=n_events)
        }
        with open(args.augment_structural, "w", encoding="utf-8") as output:
            json.dump(results, output, indent=2, sort_keys=True)
            output.write("\n")
    elif args.from_json:
        with open(args.from_json, encoding="utf-8") as source:
            results = json.load(source)
    else:
        results = run_benchmarks()
        with open(os.path.join(args.outdir, "results.json"), "w", encoding="utf-8") as output:
            json.dump(results, output, indent=2, sort_keys=True)
            output.write("\n")
    generate_latex_tables(results, outdir=args.outdir)


if __name__ == "__main__":
    main()
