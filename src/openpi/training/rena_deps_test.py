"""The vendored Gemini question is the commit deps/ pins, so a checkpoint's commit fixes the boxes it is served."""

import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[3]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def test_the_committed_copy_is_the_pinned_tree():
    """A tree id hashes content alone, so a committed edit to the copy fails here."""
    pin = json.loads(_git("show", "HEAD:deps/autolabel-pointing.pin.json"))
    assert (
        _git("rev-parse", "HEAD:third_party/autolabel-pointing") == pin["tree"]
    ), f"third_party/autolabel-pointing differs from its pin: change it in {pin['repo']}, then run scripts/bump_rena_dep.sh"


def test_serving_imports_the_vendored_copy():
    import autolabel_pointing

    vendored = ROOT / "third_party" / "autolabel-pointing"
    assert pathlib.Path(autolabel_pointing.__file__).resolve().is_relative_to(vendored)
