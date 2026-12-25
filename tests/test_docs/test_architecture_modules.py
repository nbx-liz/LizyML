"""``ARCHITECTURE.md`` lists every module of the package, and only those.

Its module tree had fallen 53 modules behind the package before this test.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "lizyml"
#: Generated at build time and not in the repository (pyproject.toml, build hook).
GENERATED = "_version.py"

#: One entry per line: its branch, its name, and any description.
_ENTRY = re.compile(
    r"(?P<indent>(?:[│ ] {3})*)[├└]── (?P<name>[A-Za-z0-9_]+(?:\.py|/))"
    r"(?:\s.*)?"
)


def listed_modules(text: str) -> list[str]:
    """The package-relative module paths in the document's module tree."""
    section = text.split("\n## モジュール構成\n", 1)[1]
    tree = section.split("```\n", 1)[1].split("\n```", 1)[0]
    root, *lines = tree.splitlines()
    assert root == "lizyml/", f"the tree's root is not the package: {root!r}"
    parents: list[str] = []
    found: list[str] = []
    for line in lines:
        if line in ("", "│"):
            continue
        match = _ENTRY.fullmatch(line)
        assert match is not None, f"unreadable line in the module tree: {line!r}"
        depth = len(match["indent"]) // 4
        assert depth <= len(parents), f"entry without a parent directory: {line!r}"
        parents = parents[:depth]
        if match["name"].endswith("/"):
            parents.append(match["name"])
        else:
            found.append("".join(parents) + match["name"])
    # A line gives one module, so any other file name in the tree, however it
    # is written, is an entry the lines above did not read.
    names = tree.count(".py")
    assert names == len(found), f"{names} file names on {len(found)} module lines"
    return found


def actual_modules(package: Path = PACKAGE) -> set[str]:
    modules = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if path.name != "__init__.py"
    }
    return modules - {GENERATED}


def check(text: str, actual: set[str]) -> None:
    listed = listed_modules(text)
    assert sorted(set(listed)) == sorted(listed), "a module is listed twice"
    assert sorted(actual - set(listed)) == [], "modules the tree does not list"
    assert sorted(set(listed) - actual) == [], "listed modules that do not exist"


def test_the_module_tree_lists_exactly_the_modules_of_the_package() -> None:
    actual = actual_modules()
    assert len(actual) > 100
    check((REPO / "ARCHITECTURE.md").read_text(encoding="utf-8"), actual)


TREE = """
## モジュール構成

```
lizyml/
│
├── a.py    text about b
│
└── core/
    └── c.py    text
```
"""


def test_a_matching_tree_passes() -> None:
    check(TREE, {"a.py", "core/c.py"})


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("lizyml/\n", "other/\n"),
        ("├── a.py    text about b\n", ""),
        ("├── a.py    text about b\n", "├── a.py    text\n├── a.py    text\n"),
        ("a.py    text about b", "a.py / a.py"),
        ("a.py    text about b", "a.py    / a.py"),
        ("a.py    text about b", "a.py    \t/ a.py"),
        ("a.py    text about b", "a.py\t/ a.py"),
        ("a.py    text about b", "a.py    \u3000/ a.py"),
        ("a.py    text about b", "a.py    a.py"),
        ("a.py    text about b", "a.py, a.py"),
        ("a.py    text about b", "a.py    text\nx.py"),
        ("a.py    text about b", "a.py    text    ├── a.py    text"),
        ("a.py    text about b", "a.py    text, see core/c.py"),
        ("    └── c.py", "└── c.py"),
        ("└── core/", "└── other/"),
        ("c.py", "gone.py"),
    ],
)
def test_a_tree_that_differs_from_the_package_fails(old: str, new: str) -> None:
    assert TREE.count(old) == 1
    with pytest.raises(AssertionError):
        check(TREE.replace(old, new), {"a.py", "core/c.py"})


def test_only_the_generated_version_module_of_the_root_is_exempt(
    tmp_path: Path,
) -> None:
    (tmp_path / "core").mkdir()
    for name in ("__init__.py", "_version.py", "core/__init__.py", "core/_version.py"):
        (tmp_path / name).touch()
    assert actual_modules(tmp_path) == {"core/_version.py"}
