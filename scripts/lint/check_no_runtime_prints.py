#!/usr/bin/env python3
# Adapted from SGLang: scripts/lint/check_no_runtime_prints.py
"""Pre-commit diff-ratchet rejecting newly added bare `print()` calls in runtime code."""

from __future__ import annotations

import ast
import os
import sys
import warnings
from pathlib import Path

from _diff_ratchet import MAIN_REFS, REPO_ROOT, changed_files, find_base, git

SCAN_PREFIX = "python/loopsgl/"
EXCLUDED_PREFIXES = (
    "python/loopsgl/benchmark/",
    "python/loopsgl/cli/",
    "python/loopsgl/test/",
)


def is_main_guard(node: ast.expr) -> bool:
    if not isinstance(node, ast.Compare) or len(node.ops) != 1:
        return False
    if not isinstance(node.ops[0], ast.Eq):
        return False
    sides = [node.left, *node.comparators]
    has_name = any(isinstance(side, ast.Name) and side.id == "__name__" for side in sides)
    has_main = any(isinstance(side, ast.Constant) and side.value == "__main__" for side in sides)
    return has_name and has_main


def scanned(path: str) -> bool:
    if not path.startswith(SCAN_PREFIX) or not path.endswith(".py"):
        return False
    if path.startswith(EXCLUDED_PREFIXES):
        return False
    name = Path(path).name
    if name.startswith(("bench_", "test_")) or name.endswith("_test.py"):
        return False
    return True


def scan_source(source: bytes, path: str) -> list[int]:
    tree = ast.parse(source, filename=path)
    lines: list[int] = []

    def walk(node: ast.AST) -> None:
        if isinstance(node, ast.If) and is_main_guard(node.test):
            for stmt in node.orelse:
                walk(stmt)
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ):
            lines.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(tree)
    lines.sort()
    return lines


def main() -> int:
    in_ci = bool(os.environ.get("GITHUB_ACTIONS"))
    base = find_base(in_ci)
    if base is None:
        if in_ci:
            print("ERROR: no base commit to compare with; check out with history.")
            return 1
        refs = " or ".join(MAIN_REFS)
        print(f"NOTE: skipped, no {refs} to compare with; CI runs this check.")
        return 0

    warnings.simplefilter("ignore", SyntaxWarning)
    old_paths, new_paths = changed_files(base, scanned)

    before = 0
    for path in old_paths:
        try:
            before += len(scan_source(git("show", f"{base}:{path}").stdout, path))
        except SyntaxError:
            pass

    after = 0
    sites: list[str] = []
    for path in new_paths:
        try:
            lines = scan_source((REPO_ROOT / path).read_bytes(), path)
        except SyntaxError as e:
            print(f"ERROR: cannot parse {path}: {e}")
            return 1
        after += len(lines)
        if lines:
            sites.append(f"{path}: lines {', '.join(map(str, lines))}")

    if after > before:
        print(
            f"ERROR: this change raises bare `print()` calls in runtime code "
            f"(`{SCAN_PREFIX}`) from {before} to {after}:"
        )
        for site in sites:
            print(f"  {site}")
        print(
            "Use `logger.*` for permanent runtime logs and remove temporary debug prints "
            "before committing. If these came in with a merge of main, fetch main and rerun."
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
