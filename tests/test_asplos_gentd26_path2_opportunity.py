from scripts.asplos_gentd26_path2_opportunity import cache_metrics, classify


def useful_metrics():
    # Cyclic pressure with a working set larger than capacity gives Belady room.
    keys = list("abcabcabc") * 20
    return cache_metrics(keys, capacities=(2,))


def test_positive_semantic_action_plant():
    assert classify(
        useful_metrics(), observed_semantic_field=True, semantic_action_fraction=0.05
    ) == "SEMANTIC_ACTION_CANDIDATE"


def test_negative_explicit_cache_only_plant():
    assert classify(
        useful_metrics(), observed_semantic_field=False, semantic_action_fraction=0.0
    ) == "EXPLICIT_CACHE_ONLY"


def test_no_dynamics_plant():
    metrics = cache_metrics(["a"] * 100, capacities=(1,))
    assert classify(
        metrics, observed_semantic_field=False, semantic_action_fraction=0.0
    ) == "NO_CONSEQUENTIAL_CACHE_DYNAMICS"


def test_malformed_rows_indeterminate_plant():
    assert classify(
        useful_metrics(),
        observed_semantic_field=False,
        semantic_action_fraction=0.0,
        exclusion_fraction=0.011,
    ) == "INDETERMINATE_TRACE"


def test_unjoinable_claimed_partition_indeterminate_plant():
    assert classify(
        useful_metrics(),
        observed_semantic_field=True,
        semantic_action_fraction=0.20,
        claimed_partition_joinable=False,
    ) == "INDETERMINATE_TRACE"


def test_belady_never_worse_than_lru():
    for row in cache_metrics(list("abacabadabacabae"), capacities=(1, 2, 3, 4)):
        assert row["belady_misses"] <= row["lru_misses"]
