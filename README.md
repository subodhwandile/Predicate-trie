# PredicateIndex

A Python data structure for **efficient reverse-query matching**. Store predicates (rules/conditions), and when a new event arrives, find all matching predicates — without scanning every rule.

Includes two implementations:
- **`PredicateIndex`** — flat per-attribute indexes (hash maps + sorted lists)
- **`PredicateTrie`** — a novel trie-based structure where common condition prefixes are shared

## The Problem

You have thousands of rules. Events stream in constantly. For each event, you need to know: **which rules match?**

```
Rules:                              Event:
  "cpu > 80 AND region = us-east"     {cpu: 95, region: "us-east", mem: 40}
  "cpu > 95"                              |
  "mem > 85"                              |  Which rules fire?
  "status IN [error, critical]"           |
  ... (50,000 more)                       v
                                    [rule 0, rule 1]  ← answers in sub-linear time
```

**Brute force** checks every rule for every event — O(n) per event. PredicateIndex uses indexed lookups to skip rules that can't match. PredicateTrie goes further by sharing structure between predicates with common conditions.

## Install

```bash
pip install predicate-index
```

Or just copy `predicate_index/` into your project — zero dependencies, pure Python stdlib.

## Quick Start

```python
from predicate_index import PredicateTrie  # or PredicateIndex

idx = PredicateTrie()

# Register rules with MongoDB-style query syntax
idx.add({"cpu": {"$gt": 80}, "region": "us-east"}, metadata="high-cpu-alert")
idx.add({"cpu": {"$gt": 95}}, metadata="critical-cpu")
idx.add({"status": {"$in": ["error", "critical"]}}, metadata="error-alert")
idx.add({"latency_ms": {"$gte": 500, "$lt": 2000}}, metadata="slow-request")

# Match incoming events
matches = idx.match({"cpu": 97, "region": "us-east", "mem": 40})

# Get metadata with matches
for pred_id, meta in idx.match_with_metadata(event):
    print(f"Triggered: {meta}")
```

## API

Both `PredicateIndex` and `PredicateTrie` share the same API:

### `idx.add(conditions, mode="and", metadata=None) -> int`

Register a predicate. Returns a unique ID.

```python
# Equality (shorthand)
idx.add({"region": "us-east"})

# Equality (explicit)
idx.add({"region": {"$eq": "us-east"}})

# Range
idx.add({"cpu": {"$gt": 80}})
idx.add({"age": {"$gte": 18, "$lt": 65}})

# Not equal
idx.add({"status": {"$ne": "healthy"}})

# Set membership
idx.add({"env": {"$in": ["staging", "production"]}})

# Multi-attribute (AND — all must match)
idx.add({"cpu": {"$gt": 80}, "region": "us-east", "env": "production"})

# OR mode (any condition is enough)
idx.add({"cpu": {"$gt": 95}, "mem": {"$gt": 95}}, mode="or")

# Attach metadata
idx.add({"cpu": {"$gt": 80}}, metadata={"action": "page_oncall", "team": "infra"})
```

### `idx.match(event) -> list[int]`

Find all predicate IDs matching an event (a `dict` of attribute -> value pairs).

### `idx.match_with_metadata(event) -> list[tuple[int, Any]]`

Same as `match()` but returns `(predicate_id, metadata)` tuples.

### `idx.remove(pred_id) -> bool`

Remove a predicate. Returns `True` if it existed.

### `idx.get(pred_id) -> Predicate | None`

Retrieve a predicate object by ID.

### `len(idx)` / `pred_id in idx`

Standard collection operations.

### `trie.stats() -> dict` *(PredicateTrie only)*

Returns trie structure statistics: node count, max depth, shared nodes.

## Supported Operators

| Operator | Meaning | Example |
|----------|---------|---------|
| `$eq` | Equal (default) | `{"region": {"$eq": "us-east"}}` |
| `$ne` | Not equal | `{"status": {"$ne": "healthy"}}` |
| `$gt` | Greater than | `{"cpu": {"$gt": 80}}` |
| `$gte` | Greater than or equal | `{"cpu": {"$gte": 80}}` |
| `$lt` | Less than | `{"temp": {"$lt": 32}}` |
| `$lte` | Less than or equal | `{"temp": {"$lte": 32}}` |
| `$in` | Value in set | `{"env": {"$in": ["prod", "staging"]}}` |

## Architecture: Two Implementations

### PredicateIndex (v1 — Flat Index)

Maintains independent per-attribute indexes:

```
Attribute "cpu":   [gt_sorted: (50,P3), (80,P1), (90,P2)]  ← binary search
Attribute "region": {eq: {"us-east": {P1,P4}, "eu-west": {P5}}} ← hash lookup
```

On `match()`, queries each attribute index independently, then intersects results by counting satisfied conditions per predicate.

**Complexity:** O(A * (log T + M)) per event, where A = attributes, T = thresholds, M = matches.

### PredicateTrie (v2 — Novel Trie Structure)

Organizes predicates into a tree where common condition prefixes are shared:

```
Root
├── attr="region"
│   ├── [eq:"us-east"] ──→ shared node (10,000 predicates pass through here)
│   │   ├── attr="cpu"
│   │   │   ├── [gt:80] → terminal: {P1, P7, P42, ...}
│   │   │   └── [gt:90] → terminal: {P2, P15, ...}
│   │   └── attr="mem"
│   │       └── [gt:70] → terminal: {P3, ...}
│   └── [eq:"eu-west"] ──→ ...
└── attr="cpu"
    └── [gt:95] → terminal: {P4}
```

**Key innovations:**
- **Structural sharing:** Predicates with `region="us-east"` share ONE trie node. One hash lookup prunes/keeps all of them.
- **Early pruning:** If `region` doesn't match, entire subtrees (and all their predicates) are skipped instantly.
- **Smart ordering:** Equality conditions are sorted before range conditions in the trie path, maximizing sharing at upper levels.
- **Heterogeneous branching:** Each trie node uses hash maps for equality (O(1)), sorted lists with binary search for ranges (O(log n)), and linear scan for NE/IN.

**Complexity:** O(D * B_avg) per event, where D = trie depth, B_avg = average matching branches. In practice B_avg << n.

### When to use which

| Scenario | Use |
|----------|-----|
| Predicates share equality conditions (region, env, type) | `PredicateTrie` — up to **8x faster** |
| Purely range-based predicates, no shared prefixes | `PredicateIndex` — simpler, less overhead |
| Need a drop-in solution, don't want to think about it | `PredicateTrie` — never worse, often much better |

## Benchmarks

```
50,000 predicates, 1,000 events

[diverse workload — low sharing]
  Brute force          10330ms     1.0x
  PredicateIndex (v1)   9060ms     1.1x
  PredicateTrie  (v2)   1262ms     8.2x

[clustered workload — high sharing]
  Brute force          12076ms     1.0x
  PredicateIndex (v1)  13148ms     0.9x
  PredicateTrie  (v2)   1755ms     6.9x
```

Run yourself:

```bash
python benchmarks/bench.py
```

## Use Cases

- **Monitoring/Alerting** — match server metrics against alert rules
- **Ad Targeting** — match user profiles against campaign targeting criteria
- **Content-Based Pub/Sub** — route events to subscribers based on content filters
- **E-commerce** — price watches, restock alerts, saved search notifications
- **Security** — match network events against detection rules
- **IoT** — trigger actions when sensor readings match configured thresholds

## Development

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/Predicate-Index.git
cd Predicate-Index

# Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Test (75 tests)
pytest -v

# Run examples
python examples/monitoring_alerts.py
python examples/ad_targeting.py

# Benchmark
python benchmarks/bench.py
```

## Roadmap

- [ ] `$regex` operator for pattern matching
- [ ] Nested boolean combinators (`$and`, `$or`, `$not` at any depth)
- [ ] Frequency-adaptive trie rebalancing
- [ ] Thread-safe variant
- [ ] Serialization (save/load to disk)

## License

MIT
