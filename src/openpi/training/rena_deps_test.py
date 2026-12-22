"""The vendored rena packages are the commits deps/ pins, so a checkpoints commit fixes its prompts and servings."""

import importlib
import json
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
DEPS = {
    "autolabel-pointing": "autolabel_pointing",
    "autolabel-prompts": "autolabel_prompts",
    "rena-task-grammar": "rena_task_grammar",
}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


@pytest.mark.parametrize("dep", DEPS)
def test_the_committed_copy_is_the_pinned_tree(dep):
    """A tree id hashes content alone, so a committed edit to the copy fails here."""
    pin = json.loads(_git("show", f"HEAD:deps/{dep}.pin.json"))
    assert _git("rev-parse", f"HEAD:third_party/{dep}") == pin["tree"], (
        f"third_party/{dep} differs from its pin: change it in {pin['repo']}, then run scripts/bump_rena_dep.sh"
    )


@pytest.mark.parametrize("dep", DEPS)
def test_imports_resolve_to_the_vendored_copy(dep):
    module = importlib.import_module(DEPS[dep])
    assert pathlib.Path(module.__file__).resolve().is_relative_to(ROOT / "third_party" / dep)
