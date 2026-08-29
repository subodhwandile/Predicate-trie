"""
Example: Ad campaign targeting.

Each campaign has targeting rules (predicates). When a user visits a page,
find all campaigns whose targeting criteria match the user's profile.
"""

from predicate_index import PredicateIndex


def main():
    idx = PredicateIndex()

    # ── Register ad campaigns ───────────────────────────────────
    idx.add(
        {"age": {"$gte": 18, "$lte": 35}, "country": {"$in": ["US", "CA"]}},
        metadata="Nike Summer Sale — Young adults in North America",
    )
    idx.add(
        {"age": {"$gte": 25}, "interest": "tech"},
        metadata="AWS Cloud Credits — Tech professionals",
    )
    idx.add(
        {"country": "IN", "language": "hi"},
        metadata="Flipkart Big Billion Days — Hindi-speaking Indian users",
    )
    idx.add(
        {"age": {"$gte": 13, "$lt": 18}},
        metadata="Duolingo Student Plan — Teenagers",
    )
    idx.add(
        {"purchase_count": {"$gte": 5}, "country": {"$in": ["US", "UK", "CA"]}},
        metadata="Amex Gold Card — Frequent shoppers",
    )

    print(f"Loaded {len(idx)} ad campaigns\n")

    # ── Simulate page visits ────────────────────────────────────
    visitors = [
        {"age": 28, "country": "US", "interest": "tech", "purchase_count": 12},
        {"age": 16, "country": "CA", "language": "en"},
        {"age": 30, "country": "IN", "language": "hi", "interest": "tech"},
        {"age": 45, "country": "UK", "purchase_count": 8},
    ]

    for visitor in visitors:
        matches = idx.match_with_metadata(visitor)
        print(f"Visitor: {visitor}")
        if matches:
            for _, campaign in matches:
                print(f"  -> Show: {campaign}")
        else:
            print(f"  -> (no matching campaigns)")
        print()


if __name__ == "__main__":
    main()
