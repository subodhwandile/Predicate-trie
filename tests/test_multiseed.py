from benchmarks import multiseed


def test_seeded_trial_checks_all_orders_and_reproduces_structure():
    args = ("mixed", 30, 12, 2, 42, 99, 7)
    first = multiseed.trial(*args, include_diagnostics=True)
    second = multiseed.trial(*args, include_diagnostics=True)
    assert first["methods"] == second["methods"]
    assert first["enumeration"] == second["enumeration"]
    assert set(first["renaming"]) == set(multiseed.ALIASES)
    assert len(first["enumeration"]) == len(multiseed.FIXED_ORDERS)
    assert all(len(row) == 2 for row in first["seconds"].values())


def test_speedup_range_uses_paired_repetitions_from_each_seed():
    rows = [{"seconds": {"brute-force": [10, 30], "test": [2, 10]}},
            {"seconds": {"brute-force": [8, 8], "test": [4, 4]}}]
    assert multiseed.speedups(rows, "test") == [5, 3, 2, 2]
    assert multiseed.spread(multiseed.speedups(rows, "test")) == "2.0--5.0"
