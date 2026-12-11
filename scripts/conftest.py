import pathlib
import sys

# The scripts import each other by module name, as `uv run scripts/<name>.py` puts their folder on the path.
sys.path.append(str(pathlib.Path(__file__).parent))
