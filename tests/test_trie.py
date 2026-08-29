"""Tests for PredicateTrie."""

import pytest
from predicate_index.trie import PredicateTrie


# ── Basic equality ──────────────────────────────────────────────


class TestEquality:
    def test_shorthand(self):
        t = PredicateTrie()
        p = t.add({"region": "us-east"})
        assert t.match({"region": "us-east"}) == [p]
        assert t.match({"region": "eu-west"}) == []

    def test_explicit_eq(self):
        t = PredicateTrie()
        p = t.add({"region": {"$eq": "us-east"}})
        assert t.match({"region": "us-east"}) == [p]

    def test_numeric_equality(self):
        t = PredicateTrie()
        p = t.add({"code": 200})
        assert t.match({"code": 200}) == [p]
        assert t.match({"code": 404}) == []


# ── Range operators ─────────────────────────────────────────────


class TestRangeOperators:
    def test_gt(self):
        t = PredicateTrie()
        p = t.add({"cpu": {"$gt": 80}})
        assert t.match({"cpu": 95}) == [p]
        assert t.match({"cpu": 80}) == []
        assert t.match({"cpu": 50}) == []

    def test_gte(self):
        t = PredicateTrie()
        p = t.add({"cpu": {"$gte": 80}})
        assert t.match({"cpu": 80}) == [p]
        assert t.match({"cpu": 79}) == []

    def test_lt(self):
        t = PredicateTrie()
        p = t.add({"temp": {"$lt": 32}})
        assert t.match({"temp": 20}) == [p]
        assert t.match({"temp": 32}) == []
        assert t.match({"temp": 100}) == []

    def test_lte(self):
        t = PredicateTrie()
        p = t.add({"temp": {"$lte": 32}})
        assert t.match({"temp": 32}) == [p]
        assert t.match({"temp": 33}) == []

    def test_range_between(self):
        """age >= 18 AND age < 65"""
        t = PredicateTrie()
        p = t.add({"age": {"$gte": 18, "$lt": 65}})
        assert t.match({"age": 18}) == [p]
        assert t.match({"age": 30}) == [p]
        assert t.match({"age": 64}) == [p]
        assert t.match({"age": 65}) == []
        assert t.match({"age": 17}) == []

    def test_float_thresholds(self):
        t = PredicateTrie()
        p = t.add({"score": {"$gte": 0.95}})
        assert t.match({"score": 0.99}) == [p]
        assert t.match({"score": 0.95}) == [p]
        assert t.match({"score": 0.94}) == []


# ── NE operator ─────────────────────────────────────────────────


class TestNE:
    def test_ne_basic(self):
        t = PredicateTrie()
        p = t.add({"status": {"$ne": "healthy"}})
        assert t.match({"status": "error"}) == [p]
        assert t.match({"status": "healthy"}) == []

    def test_ne_with_other_conditions(self):
        t = PredicateTrie()
        p = t.add({"status": {"$ne": "healthy"}, "region": "us-east"})
        assert t.match({"status": "error", "region": "us-east"}) == [p]
        assert t.match({"status": "healthy", "region": "us-east"}) == []
        assert t.match({"status": "error", "region": "eu-west"}) == []


# ── IN operator ─────────────────────────────────────────────────


class TestIN:
    def test_in_basic(self):
        t = PredicateTrie()
        p = t.add({"status": {"$in": ["error", "critical"]}})
        assert t.match({"status": "error"}) == [p]
        assert t.match({"status": "critical"}) == [p]
        assert t.match({"status": "ok"}) == []

    def test_in_numeric(self):
        t = PredicateTrie()
        p = t.add({"code": {"$in": [400, 401, 403, 404]}})
        assert t.match({"code": 404}) == [p]
        assert t.match({"code": 200}) == []


# ── Multi-attribute AND ─────────────────────────────────────────


class TestMultiAttribute:
    def test_and_all_must_match(self):
        t = PredicateTrie()
        p = t.add({"cpu": {"$gt": 80}, "region": "us-east"})
        assert t.match({"cpu": 95, "region": "us-east"}) == [p]
        assert t.match({"cpu": 95, "region": "eu-west"}) == []
        assert t.match({"cpu": 50, "region": "us-east"}) == []

    def test_three_attributes(self):
        t = PredicateTrie()
        p = t.add({
            "cpu": {"$gt": 80},
            "region": "us-east",
            "env": "production",
        })
        assert t.match({"cpu": 95, "region": "us-east", "env": "production"}) == [p]
        assert t.match({"cpu": 95, "region": "us-east", "env": "staging"}) == []


# ── OR mode ─────────────────────────────────────────────────────


class TestORMode:
    def test_or_any_matches(self):
        t = PredicateTrie()
        p = t.add({"cpu": {"$gt": 90}, "mem": {"$gt": 90}}, mode="or")
        assert p in t.match({"cpu": 95, "mem": 50})
        assert p in t.match({"cpu": 50, "mem": 95})
        assert p in t.match({"cpu": 95, "mem": 95})
        assert p not in t.match({"cpu": 50, "mem": 50})

    def test_or_single_attribute_enough(self):
        t = PredicateTrie()
        p = t.add({"a": 1, "b": 2, "c": 3}, mode="or")
        assert p in t.match({"a": 1})
        assert p in t.match({"b": 2})
        assert t.match({"a": 999}) == []


# ── Multiple predicates ─────────────────────────────────────────


class TestMultiplePredicates:
    def test_overlapping_predicates(self):
        t = PredicateTrie()
        p1 = t.add({"cpu": {"$gt": 80}}, metadata="high-cpu")
        p2 = t.add({"cpu": {"$gt": 90}}, metadata="critical-cpu")
        p3 = t.add({"mem": {"$gt": 70}}, metadata="high-mem")

        result = t.match({"cpu": 95, "mem": 50})
        assert p1 in result
        assert p2 in result
        assert p3 not in result

        result = t.match({"cpu": 85, "mem": 80})
        assert p1 in result
        assert p2 not in result
        assert p3 in result

    def test_match_with_metadata(self):
        t = PredicateTrie()
        t.add({"cpu": {"$gt": 80}}, metadata={"action": "warn"})
        t.add({"cpu": {"$gt": 95}}, metadata={"action": "page"})

        results = t.match_with_metadata({"cpu": 97})
        metas = [m for _, m in results]
        assert {"action": "warn"} in metas
        assert {"action": "page"} in metas

    def test_shared_prefix(self):
        """Predicates sharing a common condition should share trie nodes."""
        t = PredicateTrie()
        p1 = t.add({"region": "us-east", "cpu": {"$gt": 80}})
        p2 = t.add({"region": "us-east", "cpu": {"$gt": 90}})
        p3 = t.add({"region": "us-east", "mem": {"$gt": 70}})

        # All match when region is us-east and values are high
        result = t.match({"region": "us-east", "cpu": 95, "mem": 80})
        assert p1 in result
        assert p2 in result
        assert p3 in result

        # None match for wrong region
        result = t.match({"region": "eu-west", "cpu": 95, "mem": 80})
        assert result == []

    def test_independent_predicates(self):
        t = PredicateTrie()
        p1 = t.add({"x": 1})
        p2 = t.add({"y": 2})
        assert t.match({"x": 1}) == [p1]
        assert t.match({"y": 2}) == [p2]
        assert sorted(t.match({"x": 1, "y": 2})) == sorted([p1, p2])


# ── Remove ──────────────────────────────────────────────────────


class TestRemove:
    def test_remove_basic(self):
        t = PredicateTrie()
        p = t.add({"cpu": {"$gt": 80}})
        assert t.match({"cpu": 95}) == [p]
        assert t.remove(p) is True
        assert t.match({"cpu": 95}) == []

    def test_remove_nonexistent(self):
        t = PredicateTrie()
        assert t.remove(999) is False

    def test_remove_doesnt_break_others(self):
        t = PredicateTrie()
        p1 = t.add({"cpu": {"$gt": 80}})
        p2 = t.add({"cpu": {"$gt": 90}})
        t.remove(p1)
        assert t.match({"cpu": 95}) == [p2]

    def test_remove_shared_prefix(self):
        """Removing one predicate shouldn't affect siblings in the trie."""
        t = PredicateTrie()
        p1 = t.add({"region": "us-east", "cpu": {"$gt": 80}})
        p2 = t.add({"region": "us-east", "cpu": {"$gt": 90}})
        t.remove(p1)
        assert t.match({"region": "us-east", "cpu": 95}) == [p2]
        assert t.match({"region": "us-east", "cpu": 85}) == []

    def test_remove_in_predicate(self):
        t = PredicateTrie()
        p = t.add({"status": {"$in": ["a", "b", "c"]}})
        t.remove(p)
        assert t.match({"status": "a"}) == []

    def test_remove_or_predicate(self):
        t = PredicateTrie()
        p = t.add({"cpu": {"$gt": 90}, "mem": {"$gt": 90}}, mode="or")
        assert p in t.match({"cpu": 95})
        t.remove(p)
        assert t.match({"cpu": 95}) == []
        assert t.match({"mem": 95}) == []


# ── Edge cases ──────────────────────────────────────────────────


class TestEdgeCases:
    def test_missing_attribute_no_match(self):
        t = PredicateTrie()
        t.add({"cpu": {"$gt": 80}})
        assert t.match({"mem": 95}) == []

    def test_extra_event_attributes_ignored(self):
        t = PredicateTrie()
        p = t.add({"cpu": {"$gt": 80}})
        assert t.match({"cpu": 95, "disk": 30, "region": "eu"}) == [p]

    def test_empty_index(self):
        t = PredicateTrie()
        assert t.match({"cpu": 50}) == []

    def test_empty_event(self):
        t = PredicateTrie()
        t.add({"cpu": {"$gt": 80}})
        assert t.match({}) == []

    def test_len_and_contains(self):
        t = PredicateTrie()
        assert len(t) == 0
        p = t.add({"cpu": {"$gt": 80}})
        assert len(t) == 1
        assert p in t
        t.remove(p)
        assert len(t) == 0
        assert p not in t

    def test_get_predicate(self):
        t = PredicateTrie()
        p = t.add({"cpu": {"$gt": 80}}, metadata="test")
        pred = t.get(p)
        assert pred is not None
        assert pred.metadata == "test"
        assert t.get(999) is None

    def test_repr(self):
        t = PredicateTrie()
        assert "size=0" in repr(t)
        t.add({"x": 1})
        assert "size=1" in repr(t)

    def test_unknown_operator_raises(self):
        t = PredicateTrie()
        with pytest.raises(ValueError, match="Unknown operator"):
            t.add({"cpu": {"$badop": 5}})


# ── Trie-specific: structural sharing ───────────────────────────


class TestStructuralSharing:
    def test_shared_prefix_reduces_nodes(self):
        """Many predicates sharing a prefix should have fewer nodes than predicates."""
        t = PredicateTrie()
        for i in range(100):
            t.add({"region": "us-east", "cpu": {"$gt": i}})

        stats = t.stats()
        # 100 predicates, but the region="us-east" branch is shared.
        # Should have: root + 1 region node + 100 cpu nodes = 102 nodes
        # Much less than 100 * 2 = 200 if no sharing
        assert stats["nodes"] < 200
        assert stats["predicates"] == 100

    def test_no_sharing_when_different(self):
        """Predicates with no common conditions should not share nodes."""
        t = PredicateTrie()
        t.add({"a": 1})
        t.add({"b": 2})
        t.add({"c": 3})

        stats = t.stats()
        # root + 3 leaf nodes = 4
        assert stats["nodes"] == 4

    def test_stats(self):
        t = PredicateTrie()
        t.add({"region": "us-east", "cpu": {"$gt": 80}})
        t.add({"region": "us-east", "cpu": {"$gt": 90}})

        stats = t.stats()
        assert stats["predicates"] == 2
        assert stats["max_depth"] == 2
        assert stats["nodes"] >= 3  # root, region node, 2 cpu nodes


# ── Scale ───────────────────────────────────────────────────────


class TestScale:
    def test_10k_predicates(self):
        t = PredicateTrie()
        for i in range(10_000):
            t.add({"value": {"$gt": i}})

        matches = t.match({"value": 5000})
        assert len(matches) == 5000

        matches = t.match({"value": 0})
        assert len(matches) == 0

    def test_many_attributes(self):
        t = PredicateTrie()
        p = t.add({f"attr_{i}": i for i in range(20)})
        event = {f"attr_{i}": i for i in range(20)}
        assert t.match(event) == [p]
        partial = {f"attr_{i}": i for i in range(19)}
        assert t.match(partial) == []

    def test_shared_prefix_at_scale(self):
        """1000 predicates sharing region, diverging on cpu threshold."""
        t = PredicateTrie()
        ids = []
        for i in range(1000):
            pid = t.add({"region": "us-east", "cpu": {"$gt": i}})
            ids.append(pid)

        # cpu=500 matches all predicates with threshold < 500
        matches = t.match({"region": "us-east", "cpu": 500})
        assert len(matches) == 500

        # Wrong region matches nothing
        matches = t.match({"region": "eu-west", "cpu": 500})
        assert len(matches) == 0

        stats = t.stats()
        # All 1000 share the region="us-east" node
        assert stats["nodes"] < 1500  # much less than 2000 without sharing


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
