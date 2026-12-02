import os

os.environ["JAX_PLATFORMS"] = "cpu"

from . import serve_policy


def test_catalog_fields_carry_the_roster_entry_without_its_dir():
    grammar = {"version": "f104d8817c18", "objects": ["lego"]}
    entry = {
        "id": "a/1",
        "label": "a",
        "delivered_at": "2026-09-25T03:00:00+00:00",
        "task_grammar": grammar,
        "dir": "/nvme/a/1",
    }
    assert serve_policy.catalog_fields(entry) == {
        "label": "a",
        "delivered_at": "2026-09-25T03:00:00+00:00",
        "task_grammar": grammar,
    }


def test_a_field_the_roster_lacks_is_null_and_the_label_falls_back_to_the_id():
    assert serve_policy.catalog_fields({"id": "a/1", "dir": "/nvme/a/1"}) == {
        "label": "a/1",
        "delivered_at": None,
        "task_grammar": None,
    }
