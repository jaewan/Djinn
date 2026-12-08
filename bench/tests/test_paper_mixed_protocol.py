from collections import Counter
from copy import deepcopy

from experiments.backing_actions.paper_campaign import ARMS, manifest_for


def test_frozen_draws_preserve_offers_dependencies_and_balance_six_arms():
    pattern = {"prefixes":9,"arrivals_ms":{"gallery-a":5,"gallery-b":90,"decode":310,"edit":650,
               "track":730,"gallery-feedback":540,"gallery-refined":570}, "notices_ms":{"gallery-b":80},
               "decode_notice_ms":310, "departure_ms":490}
    base = {"patterns":{"with-notice":pattern,"without-notice":dict(pattern,notices_ms={})}}
    original = deepcopy(base)
    manifests = [manifest_for(base, index) for index in range(6)]
    assert manifests == [manifest_for(base, index) for index in range(6)] and original == base
    for i in range(6):
        assert {m["paper"]["arms"][i] for m in manifests} == set(ARMS)
    neighbors = Counter(pair for m in manifests for pair in zip(m["paper"]["arms"],m["paper"]["arms"][1:]))
    assert len(neighbors)==30 and set(neighbors.values())=={1}
    for manifest in manifests:
        paper = manifest["paper"]
        assert list(manifest["patterns"]) == paper["pattern_order"] and len(paper["heldout"])==4
        assert all(manifest["patterns"][k]==v for k,v in base["patterns"].items())
        for key,src in paper["heldout"].items():
            offered=manifest["patterns"][key]
            assert set(offered)==set(base["patterns"][src])
            assert offered["decode_notice_ms"]<=offered["arrivals_ms"]["decode"]
            assert all(t<=offered["arrivals_ms"][task] for task,t in offered["notices_ms"].items())
            assert offered["arrivals_ms"]["gallery-feedback"]<offered["arrivals_ms"]["gallery-refined"]
