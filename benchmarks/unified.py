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

import platform
import random
import itertools
import statistics
import subprocess
import sys
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict

from predicate_index import PredicateIndex
from predicate_index.core import EQ, GTE, GT, IN, LT, LTE, NE, Condition, _OPERATORS
from predicate_index.trie import PredicateTrie, _TrieNode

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
        for attr, spec in p.items():
            if not isinstance(spec, dict):
                spec = {"$eq": spec}
            for dollar_op in spec:
                op = _OP_MAP.get(dollar_op, dollar_op)
                tier = _CANON_ORDER.get(op, 9)
                counts[(attr, tier)] += 1
    return {k: v / n for k, v in counts.items()}


class VariantTrie(PredicateTrie):
    """PredicateTrie with a pluggable sort key."""

    def __init__(self, ordering: str, attr_order: dict | None = None,
                 reverse_tiebreak: bool = False,
                 freq_map: dict | None = None) -> None:
        super().__init__()
        self._ordering        = ordering
        self._attr_order      = attr_order or {}
        self._reverse_tiebreak = reverse_tiebreak
        self._freq_map        = freq_map or {}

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


# ──────────────────────────────────────────────────────────────────────────────
# Benchmark runner
# ──────────────────────────────────────────────────────────────────────────────

def count_nodes_visited(trie, events: list[dict]) -> float:
    """
    Average trie nodes visited during matching, across all events.
    Deterministic (no timing noise); directly tests Proposition 4 / Theorem 2.
    Includes root in the count.
    """
    def traverse_count(node, event: dict) -> int:
        count = 1
        for attr, branch in node.branches.items():
            if attr not in event:
                continue
            v = event[attr]
            child = branch.eq.get(v)
            if child:
                count += traverse_count(child, event)
            for fset, child in branch.in_sets:
                if v in fset:
                    count += traverse_count(child, event)
            if branch.gt:
                keys = [t for t, _ in branch.gt]
                for i in range(bisect_left(keys, v)):
                    count += traverse_count(branch.gt[i][1], event)
            if branch.gte:
                keys = [t for t, _ in branch.gte]
                for i in range(bisect_right(keys, v)):
                    count += traverse_count(branch.gte[i][1], event)
            if branch.lt:
                keys = [t for t, _ in branch.lt]
                for i in range(bisect_right(keys, v), len(branch.lt)):
                    count += traverse_count(branch.lt[i][1], event)
            if branch.lte:
                keys = [t for t, _ in branch.lte]
                for i in range(bisect_left(keys, v), len(branch.lte)):
                    count += traverse_count(branch.lte[i][1], event)
            for excl, child in branch.ne.items():
                if v != excl:
                    count += traverse_count(child, event)
        return count

    return sum(traverse_count(trie._root, e) for e in events) / len(events)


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


    t0 = time.perf_counter()
    for p in preds:
        idx.add(p)
    build_ms = (time.perf_counter() - t0) * 1000

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        for e in events:
            idx.match(e)
        times.append((time.perf_counter() - t0) * 1000)

    return build_ms, statistics.mean(times), statistics.stdev(times) if n_runs > 1 else 0.0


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


def run_workload(workload: str, n: int, n_events: int = 1000, n_runs: int = 10):
    gen_fn = {"diverse": generate_diverse,
              "clustered": generate_clustered,
              "mixed": generate_mixed}[workload]

    random.seed(42)
    preds = gen_fn(n)
    random.seed(99)
    events = generate_events(n_events)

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
    ]

    # ── Build phase ────────────────────────────────────────────────
    for _, idx in methods:
        for p in preds:
            idx.add(p)

    # ── Correctness check ──────────────────────────────────────────
    for check_name, check_ordering, check_kwargs in [
        ("canonical",      "canonical",      {}),
        ("canonical-freq", "canonical-freq", {"freq_map": freq_map}),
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
        sp = bf_ms / m if m > 0 else float("inf")
        vis_str = f"{visited[name]:.1f}" if name in visited else "—"
        nc_str  = f"{node_counts[name]:,}" if name in node_counts else "—"
        print(f"  {name:<{W}} {m:>8.1f}±{s:>4.1f}ms  {sp:>7.1f}×  "
              f"{vis_str:>10}  {nc_str:>8}")

    return bf_ms, timing, avg_R, node_counts, visited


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
    for alias in ["latency", "alatency", "zlatency"]:
        random.seed(42)
        preds_orig = generate_mixed(n)
        preds = rename(preds_orig, "latency", alias)
        random.seed(99)
        events_orig = generate_events(n_events)
        events = rename_events(events_orig, "latency", alias)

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

        freq_map = compute_freq_map(preds)
        methods = [
            ("canonical",      VariantTrie("canonical")),
            ("canonical-freq", VariantTrie("canonical-freq", freq_map=freq_map)),
            ("gryphon-best",   VariantTrie("gryphon-best",
                                           {k if k != "latency" else alias: v
                                            for k, v in _GRYPHON_BEST_MIXED.items()})),
        ]
        for _, idx in methods:
            for p in preds:
                idx.add(p)
        timing = interleaved_timing(methods, events, n_runs)

        print(f"\n  attr alias='{alias}'  brute(median)={bf_ms:.0f}ms")
        print(f"  {'─'*W} {'Match (ms±σ)':>16}  {'Speedup':>8}  {'Visited/ev':>10}")
        for name, idx in methods:
            m, s = timing[name]
            sp = bf_ms / m if m > 0 else float("inf")
            vis_str = f"{count_nodes_visited(idx, events):.1f}"
            print(f"  {name:<{W}} {m:>8.1f}±{s:>4.1f}ms  {sp:>7.1f}×  {vis_str:>10}")


# ──────────────────────────────────────────────────────────────────────────────
# Hardware info
# ──────────────────────────────────────────────────────────────────────────────

def print_hardware():
    print("\n  Hardware / environment")
    print(f"  Python  : {sys.version.split()[0]}")
    print(f"  OS      : {platform.system()} {platform.release()}")
    print(f"  Machine : {platform.machine()}")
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
        else:
            cpu = platform.processor()
        print(f"  CPU     : {cpu}")
    except Exception:
        print(f"  CPU     : {platform.processor() or 'unknown'}")


def run_split_tier_diagnostic(n: int = 50_000, n_events: int = 1000, n_runs: int = 10):
    """
    Identify which tier's tie-break ordering drives performance on the
    mixed workload by reversing the alphabetical tie-break in one tier
    at a time.  See §6.2 of the paper.
    """
    print(f"\n{'━'*72}")
    print(f"  SPLIT-TIER DIAGNOSTIC: which tier drives the mixed speedup?")
    print(f"  (mixed, N={n:,})")
    print(f"{'━'*72}")

    random.seed(42)
    preds = generate_mixed(n)
    random.seed(99)
    events = generate_events(n_events)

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

    freq_map = compute_freq_map(preds)

    methods = [
        ("canonical",          VariantTrie("canonical")),
        ("canonical-rev-both", VariantTrie("canonical", reverse_tiebreak=True)),
        ("canonical-rev-EQ",   VariantTrie("canonical-rev-EQ")),
        ("canonical-rev-range",VariantTrie("canonical-rev-range")),
        ("canonical-freq",     VariantTrie("canonical-freq", freq_map=freq_map)),
    ]
    for _, idx in methods:
        for p in preds:
            idx.add(p)

    timing = interleaved_timing(methods, events, n_runs)

    W = 22
    print(f"\n  brute-force (median) {bf_ms:.0f}ms  ({bf_ms*1000/n_events:.0f}µs/event)")
    print(f"  {'─'*W} {'Match (ms±σ)':>16}  {'Speedup':>8}  {'Visited/ev':>10}")
    for name, idx in methods:
        m, s = timing[name]
        sp = bf_ms / m if m > 0 else float("inf")
        vis = count_nodes_visited(idx, events)
        print(f"  {name:<{W}} {m:>8.1f}±{s:>4.1f}ms  {sp:>7.1f}×  {vis:>10.1f}")


# ──────────────────────────────────────────────────────────────────────────────
# LaTeX table generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_latex_tables(results: dict, outdir: str = ".") -> None:
    """
    Write LaTeX snippet files that can be \\input into main.tex.
    results: {(workload, n): {method: (speedup, visited, nodes, bf_ms, avg_R)}}
    """
    import os
    os.makedirs(outdir, exist_ok=True)

    workloads = ["diverse", "clustered", "mixed"]
    sizes = [1_000, 10_000, 50_000]
    wl_labels = {
        "diverse":   r"\makecell[l]{Diverse\\(\VAR{diverse_1k_bf}\,\textmu s/ev\,@\,1k)}",
        "clustered": r"\makecell[l]{Clustered\\(\VAR{clustered_1k_bf}\,\textmu s/ev\,@\,1k)}",
        "mixed":     r"\makecell[l]{Mixed\\(\VAR{mixed_1k_bf}\,\textmu s/ev\,@\,1k)}",
    }

    methods_t1 = ["k-index", "gryphon-alpha", "gryphon-best",
                  "range-first", "random", "canonical", "canonical-freq"]

    # ── Table 1 rows ──────────────────────────────────────────────────────────
    t1_lines = []
    for wl in workloads:
        bf_1k = results.get((wl, 1_000), {}).get("_bf_ms", 200)
        label = (f"\\makecell[l]{{{wl.capitalize()}\\\\"
                 f"({int(bf_1k*1000/1000)}\\,\\textmu s/ev\\,@\\,1k)}}")
        t1_lines.append(f"\\multirow{{3}}{{*}}{{{label}}}")
        for i, n in enumerate(sizes):
            key = (wl, n)
            avg_R = results.get(key, {}).get("_avg_R", 0)
            avg_R_str = (f"{avg_R:,.0f}" if avg_R >= 1000
                         else f"{int(avg_R)}")
            row = f" & {n:,} & {avg_R_str}"
            for m in methods_t1:
                sp = results.get(key, {}).get(m, {}).get("speedup", 0)
                bold_open  = r"\textbf{" if m == "canonical-freq" else ""
                bold_close = "}" if m == "canonical-freq" else ""
                row += f" & {bold_open}{sp:.1f}$\\times${bold_close}"
            row += r" \\"
            t1_lines.append(row)
            if i < 2:
                pass  # no midrule within workload
        t1_lines.append(r"\midrule")
    # Remove last \midrule (before \bottomrule)
    if t1_lines and t1_lines[-1] == r"\midrule":
        t1_lines.pop()

    with open(os.path.join(outdir, "table1_rows.tex"), "w") as f:
        f.write("% AUTO-GENERATED by unified.py — do not edit manually\n")
        f.write("\n".join(t1_lines) + "\n")

    # ── Table 3 rows: node counts + visited/ev ────────────────────────────────
    t3_lines = []
    for wl in workloads:
        t3_lines.append(f"\\multirow{{3}}{{*}}{{{wl.capitalize()}}}")
        for i, n in enumerate(sizes):
            key = (wl, n)
            kbar = results.get(key, {}).get("_kbar", 0)
            maxnk = int(kbar * n)
            canon_n  = results.get(key, {}).get("canonical",      {}).get("nodes", 0)
            cfreq_n  = results.get(key, {}).get("canonical-freq",  {}).get("nodes", 0)
            gbest_n  = results.get(key, {}).get("gryphon-best",    {}).get("nodes", 0)
            canon_v  = results.get(key, {}).get("canonical",      {}).get("visited", 0)
            cfreq_v  = results.get(key, {}).get("canonical-freq",  {}).get("visited", 0)
            share    = (1 - canon_n / maxnk) * 100 if maxnk > 0 else 0
            row = (f" & {n:,} & {kbar:.2f} & {maxnk:,} "
                   f"& {canon_n:,} & {cfreq_n:,} & {int(share)}\\% "
                   f"& {gbest_n:,} "
                   f"& {canon_v:.1f} & {cfreq_v:.1f}")
            row += r" \\"
            t3_lines.append(row)
        t3_lines.append(r"\midrule")
    if t3_lines and t3_lines[-1] == r"\midrule":
        t3_lines.pop()

    with open(os.path.join(outdir, "table3_rows.tex"), "w") as f:
        f.write("% AUTO-GENERATED by unified.py — do not edit manually\n")
        f.write("\n".join(t3_lines) + "\n")

    print(f"\n  [LaTeX tables written to {outdir}/table1_rows.tex and table3_rows.tex]")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    N_RUNS   = 10
    N_EVENTS = 1000

    print("=" * 72)
    print("  Unified Benchmark — PredicateTrie")
    print("=" * 72)
    print_hardware()

    # Collect structured results for LaTeX generation
    all_results: dict = {}

    for workload in ["diverse", "clustered", "mixed"]:
        print(f"\n{'━'*72}")
        print(f"  WORKLOAD: {workload.upper()}")
        print(f"{'━'*72}")
        for n in [1_000, 10_000, 50_000]:
            bf_ms, timing, avg_R, node_counts, visited = run_workload(
                workload, n, N_EVENTS, N_RUNS)
            key = (workload, n)
            all_results[key] = {"_bf_ms": bf_ms, "_avg_R": avg_R}
            # Compute avg k-bar from node counts
            avg_k = node_counts.get("canonical", 0) / n if n > 0 else 0
            all_results[key]["_kbar"] = avg_k
            for name, (med, _) in timing.items():
                sp = bf_ms / med if med > 0 else 0
                all_results[key][name] = {
                    "speedup": sp,
                    "nodes":   node_counts.get(name, 0),
                    "visited": visited.get(name, 0),
                }

    run_renaming_robustness(n=50_000, n_events=N_EVENTS, n_runs=N_RUNS)
    run_split_tier_diagnostic(n=50_000, n_events=N_EVENTS, n_runs=N_RUNS)
    print()

    # Write LaTeX tables
    generate_latex_tables(all_results, outdir="benchmarks/latex_tables")


if __name__ == "__main__":
    main()
