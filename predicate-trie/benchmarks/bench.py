"""
Benchmark: Brute Force vs PredicateIndex (v1) vs PredicateTrie (v2).

Tests two workload types:
  - "diverse":  predicates on different attributes, low sharing
  - "clustered": many predicates sharing equality prefixes, high sharing

Run: python benchmarks/bench.py
"""

import random
import time
from predicate_index import PredicateIndex
from predicate_index.trie import PredicateTrie


# ── Brute force baseline ────────────────────────────────────────

_OPS = {
    "$eq": lambda a, b: a == b,
    "$ne": lambda a, b: a != b,
    "$gt": lambda a, b: a > b,
    "$gte": lambda a, b: a >= b,
    "$lt": lambda a, b: a < b,
    "$lte": lambda a, b: a <= b,
    "$in": lambda a, b: a in b,
}


def brute_force_match(predicates: list[dict], event: dict) -> list[int]:
    results = []
    for i, pred in enumerate(predicates):
        match = True
        for attr, spec in pred.items():
            if attr not in event:
                match = False
                break
            if not isinstance(spec, dict):
                spec = {"$eq": spec}
            for op, val in spec.items():
                if not _OPS[op](event[attr], val):
                    match = False
                    break
            if not match:
                break
        if match:
            results.append(i)
    return results


# ── Workload generators ─────────────────────────────────────────

REGIONS = ["us-east", "us-west", "eu-west", "eu-east", "ap-south"]
ENVS = ["production", "staging", "development"]


def generate_diverse(n: int) -> list[dict]:
    """Predicates on varied attributes — low sharing potential."""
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
            preds.append({
                "cpu": {"$gt": random.randint(50, 95)},
                "region": random.choice(REGIONS),
                "env": random.choice(ENVS),
            })
    return preds


def generate_clustered(n: int) -> list[dict]:
    """Predicates sharing equality prefixes — high sharing potential.
    This simulates real-world alert systems where many rules share
    region/env filters but diverge on metric thresholds."""
    preds = []
    for _ in range(n):
        pred: dict = {}
        # 80% chance of region filter (creates shared prefix)
        if random.random() < 0.8:
            pred["region"] = random.choice(REGIONS)
        # 60% chance of env filter
        if random.random() < 0.6:
            pred["env"] = random.choice(ENVS)
        # Always one metric condition
        metric = random.choice(["cpu", "mem", "latency"])
        if metric == "latency":
            lo = random.randint(100, 1000)
            pred["latency"] = {"$gte": lo, "$lt": lo + random.randint(100, 2000)}
        else:
            pred[metric] = {"$gt": random.randint(50, 95)}
        preds.append(pred)
    return preds


def generate_events(n: int) -> list[dict]:
    return [
        {
            "cpu": random.randint(0, 100),
            "mem": random.randint(0, 100),
            "latency": random.randint(50, 5000),
            "region": random.choice(REGIONS),
            "env": random.choice(ENVS),
        }
        for _ in range(n)
    ]


# ── Benchmark runner ────────────────────────────────────────────

def bench(raw_preds: list[dict], events: list[dict], label: str):
    n_preds = len(raw_preds)
    n_events = len(events)

    # Build PredicateIndex (v1)
    v1 = PredicateIndex()
    t0 = time.perf_counter()
    for p in raw_preds:
        v1.add(p)
    v1_build = time.perf_counter() - t0

    # Build PredicateTrie (v2)
    v2 = PredicateTrie()
    t0 = time.perf_counter()
    for p in raw_preds:
        v2.add(p)
    v2_build = time.perf_counter() - t0

    # Benchmark brute force
    t0 = time.perf_counter()
    bf_results = [brute_force_match(raw_preds, e) for e in events]
    bf_time = time.perf_counter() - t0

    # Benchmark v1
    t0 = time.perf_counter()
    v1_results = [v1.match(e) for e in events]
    v1_time = time.perf_counter() - t0

    # Benchmark v2
    t0 = time.perf_counter()
    v2_results = [v2.match(e) for e in events]
    v2_time = time.perf_counter() - t0

    # Verify correctness
    for i in range(n_events):
        bf = sorted(bf_results[i])
        r1 = sorted(v1_results[i])
        r2 = sorted(v2_results[i])
        assert bf == r1, f"v1 mismatch at event {i}"
        assert bf == r2, f"v2 mismatch at event {i}"

    avg_matches = sum(len(r) for r in bf_results) / n_events
    stats = v2.stats()

    print(f"  [{label}] {n_preds:,} predicates, {n_events:,} events, avg {avg_matches:.0f} matches/event")
    print(f"  Trie stats: {stats['nodes']} nodes, depth {stats['max_depth']}")
    print()
    print(f"  {'':20s} {'Build':>10s} {'Match':>10s} {'per event':>12s} {'Speedup':>10s}")
    print(f"  {'─'*20} {'─'*10} {'─'*10} {'─'*12} {'─'*10}")
    print(f"  {'Brute force':20s} {'—':>10s} {bf_time*1000:>8.1f}ms {bf_time/n_events*1e6:>9.1f} us {'1.0x':>10s}")
    print(f"  {'PredicateIndex (v1)':20s} {v1_build*1000:>8.1f}ms {v1_time*1000:>8.1f}ms {v1_time/n_events*1e6:>9.1f} us {bf_time/v1_time:>9.1f}x")
    print(f"  {'PredicateTrie  (v2)':20s} {v2_build*1000:>8.1f}ms {v2_time*1000:>8.1f}ms {v2_time/n_events*1e6:>9.1f} us {bf_time/v2_time:>9.1f}x")
    print()


def main():
    print("=" * 72)
    print("  PredicateIndex Benchmark — Brute Force vs v1 (flat) vs v2 (trie)")
    print("=" * 72)

    n_events = 1000

    for n_preds in [1_000, 10_000, 50_000]:
        print(f"\n{'━' * 72}")
        print(f"  {n_preds:,} PREDICATES")
        print(f"{'━' * 72}\n")

        random.seed(42)
        events = generate_events(n_events)

        random.seed(42)
        bench(generate_diverse(n_preds), events, "diverse")

        random.seed(42)
        bench(generate_clustered(n_preds), events, "clustered")


if __name__ == "__main__":
    main()
