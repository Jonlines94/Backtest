"""CI helper: stamp btlab/version.py from the git tag (v1.2.3 -> 1.2.3)."""
import os
import pathlib
import sys

tag = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GITHUB_REF_NAME", "")
version = tag.lstrip("vV").strip()
if not version or not version[0].isdigit():
    sys.exit(f"not a version tag: {tag!r}")
path = pathlib.Path(__file__).resolve().parent.parent / "btlab" / "version.py"
path.write_text(f'__version__ = "{version}"\n', encoding="utf-8")
print(f"version set to {version}")
