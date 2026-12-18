import json

from jimbomind.provenance import inventory


def test_inventory_only_discloses_reorder_mask_as_a_starting_point_when_enabled():
    enabled = json.loads(json.dumps(inventory(reorder_mask=True)))
    disabled = json.loads(json.dumps(inventory(reorder_mask=False)))

    assert enabled["action_layer"]["reorder_mask"] is True
    assert disabled["action_layer"]["reorder_mask"] is False
    enabled_items = {item["item"]: item for item in enabled["external"]}
    disabled_items = {item["item"]: item for item in disabled["external"]}
    mask = enabled_items.pop("reorder_mask")
    assert "sim/src/balatro/order_mask.rs" in mask["sha256"]
    assert enabled_items == disabled_items
    assert enabled["observation_features"] == disabled["observation_features"]
