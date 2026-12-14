import json
from collections import Counter

from jimbomind import buckets, panel


def test_bucket_vectors_hold_for_the_implementation():
    doc = json.loads(panel.data_path("buckets-v1-vectors.json").read_text(encoding="utf-8"))
    assert doc["bucket_version"] == buckets.BUCKET_VERSION
    counts = Counter(v["bucket"] for v in doc["vectors"])
    assert counts[buckets.RESERVED] >= 20 and counts[buckets.TRAIN] >= 20
    for v in doc["vectors"]:
        assert buckets.bucket(v["seed"]) == v["bucket"], v
        assert (int(v["sha256"][:2], 16) < 0x10) == (v["bucket"] == buckets.RESERVED), v


def test_dev_panel_is_3000_reserved_unique_openings_without_human_seeds():
    p = panel.load_panel()
    assert p.name == "dev-panel-v1"
    seeds = [o.seed for o in p.openings]
    assert len(seeds) == 3000 and len(set(seeds)) == 3000
    assert Counter(o.deck for o in p.openings) == {d: 200 for d in panel.DECKS}
    assert all(buckets.is_reserved(s) for s in seeds)
    assert not set(seeds) & set(panel.human_pool_seeds())
    assert all(len(s) == 8 and set(s) <= set(panel.SEED_CHARS) for s in seeds)


def test_human_pool_seeds_are_the_30_recordings():
    seeds = panel.human_pool_seeds()
    assert len(seeds) == 30 and len(set(seeds)) == 30


def test_committed_dev_panel_is_what_the_generator_builds():
    assert panel.data_path("dev-panel-v1.json").read_text() == panel.dump_manifest(panel.build_dev_panel())


def test_per_deck_subset_is_a_stratified_prefix():
    p = panel.load_panel()
    sub = p.subset(10)
    assert Counter(o.deck for o in sub) == {d: 10 for d in panel.DECKS}
    assert {o.id for o in sub} <= {o.id for o in p.subset(20)}
