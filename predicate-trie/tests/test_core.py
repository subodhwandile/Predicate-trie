"""Tests for PredicateIndex."""

import pytest
from predicate_index import PredicateIndex


# ── Basic equality ──────────────────────────────────────────────


class TestEquality:
    def test_shorthand(self):
        idx = PredicateIndex()
        p = idx.add({"region": "us-east"})
        assert idx.match({"region": "us-east"}) == [p]
        assert idx.match({"region": "eu-west"}) == []

    def test_explicit_eq(self):
        idx = PredicateIndex()
        p = idx.add({"region": {"$eq": "us-east"}})
        assert idx.match({"region": "us-east"}) == [p]

    def test_numeric_equality(self):
        idx = PredicateIndex()
        p = idx.add({"code": 200})
        assert idx.match({"code": 200}) == [p]
        assert idx.match({"code": 404}) == []


# ── Range operators ─────────────────────────────────────────────


class TestRangeOperators:
    def test_gt(self):
        idx = PredicateIndex()
        p = idx.add({"cpu": {"$gt": 80}})
        assert idx.match({"cpu": 95}) == [p]
        assert idx.match({"cpu": 80}) == []
        assert idx.match({"cpu": 50}) == []

    def test_gte(self):
        idx = PredicateIndex()
        p = idx.add({"cpu": {"$gte": 80}})
        assert idx.match({"cpu": 80}) == [p]
        assert idx.match({"cpu": 79}) == []

    def test_lt(self):
        idx = PredicateIndex()
        p = idx.add({"temp": {"$lt": 32}})
        assert idx.match({"temp": 20}) == [p]
        assert idx.match({"temp": 32}) == []
        assert idx.match({"temp": 100}) == []

    def test_lte(self):
        idx = PredicateIndex()
        p = idx.add({"temp": {"$lte": 32}})
        assert idx.match({"temp": 32}) == [p]
        assert idx.match({"temp": 33}) == []

    def test_range_between(self):
        """age >= 18 AND age < 65"""
        idx = PredicateIndex()
        p = idx.add({"age": {"$gte": 18, "$lt": 65}})
        assert idx.match({"age": 18}) == [p]
        assert idx.match({"age": 30}) == [p]
        assert idx.match({"age": 64}) == [p]
        assert idx.match({"age": 65}) == []
        assert idx.match({"age": 17}) == []

    def test_float_thresholds(self):
        idx = PredicateIndex()
        p = idx.add({"score": {"$gte": 0.95}})
        assert idx.match({"score": 0.99}) == [p]
        assert idx.match({"score": 0.95}) == [p]
        assert idx.match({"score": 0.94}) == []


# ── NE operator ─────────────────────────────────────────────────


class TestNE:
    def test_ne_basic(self):
        idx = PredicateIndex()
        p = idx.add({"status": {"$ne": "healthy"}})
        assert idx.match({"status": "error"}) == [p]
        assert idx.match({"status": "healthy"}) == []

    def test_ne_with_other_conditions(self):
        idx = PredicateIndex()
        p = idx.add({"status": {"$ne": "healthy"}, "region": "us-east"})
        assert idx.match({"status": "error", "region": "us-east"}) == [p]
        assert idx.match({"status": "healthy", "region": "us-east"}) == []
        assert idx.match({"status": "error", "region": "eu-west"}) == []


# ── IN operator ─────────────────────────────────────────────────


class TestIN:
    def test_in_basic(self):
        idx = PredicateIndex()
        p = idx.add({"status": {"$in": ["error", "critical"]}})
        assert idx.match({"status": "error"}) == [p]
        assert idx.match({"status": "critical"}) == [p]
        assert idx.match({"status": "ok"}) == []

    def test_in_numeric(self):
        idx = PredicateIndex()
        p = idx.add({"code": {"$in": [400, 401, 403, 404]}})
        assert idx.match({"code": 404}) == [p]
        assert idx.match({"code": 200}) == []


# ── Multi-attribute AND ─────────────────────────────────────────


class TestMultiAttribute:
    def test_and_all_must_match(self):
        idx = PredicateIndex()
        p = idx.add({"cpu": {"$gt": 80}, "region": "us-east"})
        assert idx.match({"cpu": 95, "region": "us-east"}) == [p]
        assert idx.match({"cpu": 95, "region": "eu-west"}) == []
        assert idx.match({"cpu": 50, "region": "us-east"}) == []

    def test_three_attributes(self):
        idx = PredicateIndex()
        p = idx.add({
            "cpu": {"$gt": 80},
            "region": "us-east",
            "env": "production",
        })
        assert idx.match({"cpu": 95, "region": "us-east", "env": "production"}) == [p]
        assert idx.match({"cpu": 95, "region": "us-east", "env": "staging"}) == []


# ── OR mode ─────────────────────────────────────────────────────


class TestORMode:
    def test_or_any_matches(self):
        idx = PredicateIndex()
        p = idx.add({"cpu": {"$gt": 90}, "mem": {"$gt": 90}}, mode="or")
        assert idx.match({"cpu": 95, "mem": 50}) == [p]
        assert idx.match({"cpu": 50, "mem": 95}) == [p]
        assert idx.match({"cpu": 95, "mem": 95}) == [p]
        assert idx.match({"cpu": 50, "mem": 50}) == []

    def test_or_single_attribute_enough(self):
        idx = PredicateIndex()
        p = idx.add({"a": 1, "b": 2, "c": 3}, mode="or")
        assert idx.match({"a": 1}) == [p]
        assert idx.match({"b": 2}) == [p]
        assert idx.match({"a": 999}) == []


# ── Multiple predicates ─────────────────────────────────────────


class TestMultiplePredicates:
    def test_overlapping_predicates(self):
        idx = PredicateIndex()
        p1 = idx.add({"cpu": {"$gt": 80}}, metadata="high-cpu")
        p2 = idx.add({"cpu": {"$gt": 90}}, metadata="critical-cpu")
        p3 = idx.add({"mem": {"$gt": 70}}, metadata="high-mem")

        result = idx.match({"cpu": 95, "mem": 50})
        assert p1 in result
        assert p2 in result
        assert p3 not in result

        result = idx.match({"cpu": 85, "mem": 80})
        assert p1 in result
        assert p2 not in result
        assert p3 in result

    def test_match_with_metadata(self):
        idx = PredicateIndex()
        idx.add({"cpu": {"$gt": 80}}, metadata={"action": "warn"})
        idx.add({"cpu": {"$gt": 95}}, metadata={"action": "page"})

        results = idx.match_with_metadata({"cpu": 97})
        metas = [m for _, m in results]
        assert {"action": "warn"} in metas
        assert {"action": "page"} in metas

    def test_independent_predicates_dont_interfere(self):
        idx = PredicateIndex()
        p1 = idx.add({"x": 1})
        p2 = idx.add({"y": 2})
        assert idx.match({"x": 1}) == [p1]
        assert idx.match({"y": 2}) == [p2]
        assert idx.match({"x": 1, "y": 2}) == [p1, p2]


# ── Remove ──────────────────────────────────────────────────────


class TestRemove:
    def test_remove_basic(self):
        idx = PredicateIndex()
        p = idx.add({"cpu": {"$gt": 80}})
        assert idx.match({"cpu": 95}) == [p]
        assert idx.remove(p) is True
        assert idx.match({"cpu": 95}) == []

    def test_remove_nonexistent(self):
        idx = PredicateIndex()
        assert idx.remove(999) is False

    def test_remove_doesnt_break_others(self):
        idx = PredicateIndex()
        p1 = idx.add({"cpu": {"$gt": 80}})
        p2 = idx.add({"cpu": {"$gt": 90}})
        idx.remove(p1)
        assert idx.match({"cpu": 95}) == [p2]

    def test_remove_in_predicate(self):
        idx = PredicateIndex()
        p = idx.add({"status": {"$in": ["a", "b", "c"]}})
        idx.remove(p)
        assert idx.match({"status": "a"}) == []


# ── Edge cases ──────────────────────────────────────────────────


class TestEdgeCases:
    def test_missing_attribute_no_match(self):
        idx = PredicateIndex()
        idx.add({"cpu": {"$gt": 80}})
        assert idx.match({"mem": 95}) == []

    def test_extra_event_attributes_ignored(self):
        idx = PredicateIndex()
        p = idx.add({"cpu": {"$gt": 80}})
        assert idx.match({"cpu": 95, "disk": 30, "region": "eu"}) == [p]

    def test_empty_index(self):
        idx = PredicateIndex()
        assert idx.match({"cpu": 50}) == []

    def test_empty_event(self):
        idx = PredicateIndex()
        idx.add({"cpu": {"$gt": 80}})
        assert idx.match({}) == []

    def test_len_and_contains(self):
        idx = PredicateIndex()
        assert len(idx) == 0
        p = idx.add({"cpu": {"$gt": 80}})
        assert len(idx) == 1
        assert p in idx
        idx.remove(p)
        assert len(idx) == 0
        assert p not in idx

    def test_get_predicate(self):
        idx = PredicateIndex()
        p = idx.add({"cpu": {"$gt": 80}}, metadata="test")
        pred = idx.get(p)
        assert pred is not None
        assert pred.metadata == "test"
        assert idx.get(999) is None

    def test_repr(self):
        idx = PredicateIndex()
        assert "size=0" in repr(idx)
        idx.add({"x": 1})
        assert "size=1" in repr(idx)

    def test_unknown_operator_raises(self):
        idx = PredicateIndex()
        with pytest.raises(ValueError, match="Unknown operator"):
            idx.add({"cpu": {"$badop": 5}})


# ── Scale ───────────────────────────────────────────────────────


class TestScale:
    def test_10k_predicates(self):
        idx = PredicateIndex()
        for i in range(10_000):
            idx.add({"value": {"$gt": i}})

        matches = idx.match({"value": 5000})
        assert len(matches) == 5000

        matches = idx.match({"value": 0})
        assert len(matches) == 0

    def test_many_attributes(self):
        idx = PredicateIndex()
        p = idx.add({f"attr_{i}": i for i in range(20)})
        event = {f"attr_{i}": i for i in range(20)}
        assert idx.match(event) == [p]
        # Missing one attribute -> no match (AND mode)
        partial = {f"attr_{i}": i for i in range(19)}
        assert idx.match(partial) == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
