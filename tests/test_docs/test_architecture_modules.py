"""``ARCHITECTURE.md`` lists every module of the package, and only those.

Its module tree had fallen 53 modules behind the package before this test.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "lizyml"
#: ``_version.py`` is generated at build time and not in the repository.
NOT_LISTED = {"__init__.py", "_version.py"}

_ENTRY = re.compile(
    r"^(?P<indent>(?:[│ ] {3})*)[├└]── (?P<name>[A-Za-z0-9_]+(?:\.py|/))(?:\s|$)"
)


def listed_modules(text: str) -> list[str]:
    """The package-relative module paths in the document's module tree."""
    section = text.split("\n## モジュール構成\n", 1)[1]
    tree = section.split("```\n", 1)[1].split("\n```", 1)[0]
    lines = [line for line in tree.splitlines() if re.search(r"[├└]── ", line)]
    parents: list[str] = []
    found: list[str] = []
    for line in lines:
        match = _ENTRY.match(line)
        assert match is not None, f"unreadable line in the module tree: {line!r}"
        depth = len(match["indent"]) // 4
        assert depth <= len(parents), f"entry without a parent directory: {line!r}"
        parents = parents[:depth]
        if match["name"].endswith("/"):
            parents.append(match["name"])
        else:
            found.append("".join(parents) + match["name"])
    return found


def actual_modules() -> set[str]:
    return {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if path.name not in NOT_LISTED
    }


def test_the_module_tree_lists_exactly_the_modules_of_the_package() -> None:
    listed = listed_modules((REPO / "ARCHITECTURE.md").read_text(encoding="utf-8"))
    actual = actual_modules()
    assert len(actual) > 100
    assert sorted(set(listed)) == sorted(listed), "a module is listed twice"
    assert sorted(actual - set(listed)) == [], "modules the tree does not list"
    assert sorted(set(listed) - actual) == [], "listed modules that do not exist"
