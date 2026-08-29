"""
Example: Server monitoring alert system.

Demonstrates using PredicateIndex to match incoming server metrics
against registered alert rules.
"""

from predicate_index import PredicateIndex


def main():
    idx = PredicateIndex()

    # ── Register alert rules ────────────────────────────────────
    idx.add(
        {"cpu": {"$gt": 80}, "region": "us-east"},
        metadata={"name": "High CPU in us-east", "severity": "warning"},
    )
    idx.add(
        {"cpu": {"$gt": 95}},
        metadata={"name": "CRITICAL CPU anywhere", "severity": "critical"},
    )
    idx.add(
        {"mem": {"$gt": 85}},
        metadata={"name": "High memory", "severity": "warning"},
    )
    idx.add(
        {"status": {"$in": ["error", "critical"]}, "env": "production"},
        metadata={"name": "Prod error alert", "severity": "critical"},
    )
    idx.add(
        {"latency_ms": {"$gte": 500, "$lt": 2000}},
        metadata={"name": "Slow request", "severity": "warning"},
    )
    idx.add(
        {"latency_ms": {"$gte": 2000}},
        metadata={"name": "Request timeout", "severity": "critical"},
    )

    print(f"Registered {len(idx)} alert rules\n")
    print("=" * 60)

    # ── Simulate incoming events ────────────────────────────────
    events = [
        {"cpu": 97, "mem": 60, "region": "us-east", "host": "web-01"},
        {"cpu": 45, "mem": 92, "region": "eu-west", "host": "web-02"},
        {"status": "error", "env": "production", "service": "payments"},
        {"latency_ms": 750, "path": "/api/checkout"},
        {"latency_ms": 3200, "path": "/api/search"},
        {"cpu": 50, "mem": 40, "region": "us-west", "status": "ok"},
    ]

    for event in events:
        matches = idx.match_with_metadata(event)
        print(f"\nEvent: {event}")
        if matches:
            for pid, meta in matches:
                sev = meta["severity"].upper()
                print(f"  [{sev}] {meta['name']}")
        else:
            print("  (no alerts triggered)")

    print("\n" + "=" * 60)
    print("Done.")


if __name__ == "__main__":
    main()
