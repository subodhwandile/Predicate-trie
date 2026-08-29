"""PredicateIndex — Efficient reverse-query matching."""

from predicate_index.core import (
    Condition,
    Predicate,
    PredicateIndex,
    EQ,
    NE,
    GT,
    GTE,
    LT,
    LTE,
    IN,
)
from predicate_index.trie import PredicateTrie

__version__ = "0.2.0"

__all__ = [
    "PredicateIndex",
    "PredicateTrie",
    "Predicate",
    "Condition",
    "EQ", "NE", "GT", "GTE", "LT", "LTE", "IN",
]
