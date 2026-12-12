from scripts.data.build_closedset_bank import build_bank
from src.data import load_query_bank


NODES = [
    {"id": "/m/root", "name": "Root", "child_ids": ["/m/animal"]},
    {
        "id": "/m/animal",
        "name": "Animal",
        "child_ids": ["/m/dog", "/m/cat"],
    },
    {"id": "/m/dog", "name": "Dog", "child_ids": []},
    {"id": "/m/cat", "name": "Cat", "child_ids": []},
]


def test_build_bank_appends_extras_and_writes_zero_width_text(tmp_path):
    labels = build_bank(
        {"Animal": "common", "Dog": "common", "Cat": "rare"},
        NODES,
        ["Blender", "Dog"],
        tmp_path,
    )
    assert labels == ["Animal", "Cat", "Dog", "Blender"]
    bank = load_query_bank(tmp_path)
    assert bank.labels == labels
    assert tuple(bank.text.shape) == (4, 0)


def test_child_ids_give_ancestors_within_the_bank(tmp_path):
    build_bank({"Animal": "common", "Dog": "common"}, NODES, [], tmp_path)
    bank = load_query_bank(tmp_path)
    dog = bank.index["Dog"]
    animal = bank.index["Animal"]
    assert animal in bank.ancestors[dog]
    assert bank.related[dog, animal]
