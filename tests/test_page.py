import json
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_the_page_loads_every_module() -> None:
    """The page can't look into folders, so it has a list."""
    listed = json.loads((ROOT / "web/modules.json").read_text())
    files = [path.relative_to(ROOT / "gen2smw") for path in (ROOT / "gen2smw").rglob("*.py")]
    modules = {(path.parent.as_posix(), path.stem) for path in files if path.stem != "__init__"}
    assert {(folder, name) for folder, names in listed.items() for name in names} == modules
