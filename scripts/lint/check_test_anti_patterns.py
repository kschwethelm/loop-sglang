#!/usr/bin/env python3
# Adapted from SGLang: scripts/lint/check_test_anti_patterns.py
"""Pre-commit diff-ratchet rejecting newly added test anti-patterns.

Checks:
1. Constructor bypasses (`X.__new__(...)`, excluding `super().__new__(...)`)
   under `tests/` and `python/loopsgl/test/`.
2. Mock-only `test_*` functions (only `assert_called*` / `call_args*` /
   `call_count` / `called` / `mock_calls` checks, with no observable result,
   state, or error assertion) under `tests/`.
3. AST / source-text scans (`ast.parse`, `inspect.getsource`,
   `inspect.getsourcelines`, or `.read_text()` on `__file__` / `.py` source
   paths) under `tests/`.
"""

from __future__ import annotations

import ast
import os
import sys
import warnings

from _diff_ratchet import MAIN_REFS, REPO_ROOT, changed_files, find_base, git

ALL_SCAN_PATHS = ("tests/", "python/loopsgl/test/")
TEST_ONLY_PATHS = ("tests/",)

MOCK_ASSERT_ATTRS = frozenset(
    {
        "assert_called",
        "assert_called_once",
        "assert_called_with",
        "assert_called_once_with",
        "assert_any_call",
        "assert_has_calls",
        "assert_not_called",
        "assert_awaited",
        "assert_awaited_once",
        "assert_awaited_with",
        "assert_awaited_once_with",
        "assert_any_await",
        "assert_has_awaits",
        "assert_not_awaited",
    }
)
MOCK_INSPECT_ATTRS = frozenset(
    {
        "call_args",
        "call_args_list",
        "call_count",
        "called",
        "mock_calls",
        "await_args",
        "await_args_list",
        "await_count",
    }
)
REAL_ASSERT_ATTRS = frozenset({"raises", "warns", "fail", "approx"})
SOURCE_SCAN_CALLS = {
    ("ast", "parse"),
    ("inspect", "getsource"),
    ("inspect", "getsourcelines"),
}

RULE_MESSAGES = {
    "dunder_new": (
        "`__new__` constructor bypasses in tests",
        "Construct the object normally, move the logic under test into a plain helper "
        "that tests can call directly, or drop the test if another test already covers it.",
    ),
    "mock_only": (
        "mock-only test functions (only `assert_called*` / `call_args*` / "
        "`call_count` / `called` / `mock_calls` checks, with no observable result "
        "or state check)",
        "Assert an observable return value, state transition, or error, or drop the test.",
    ),
    "source_scan": (
        "AST/source-scan calls (`ast.parse`, `inspect.getsource`, "
        "`inspect.getsourcelines`, or `.read_text()` on `.py` / `__file__` paths) in tests",
        "Test behavior directly, or move a repo-wide structural rule into `scripts/lint/`.",
    ),
}


def _call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    return fn.attr if isinstance(fn, ast.Attribute) else ""


def _references_mock_inspect(node: ast.AST) -> bool:
    return any(
        isinstance(sub, ast.Attribute) and sub.attr in MOCK_INSPECT_ATTRS for sub in ast.walk(node)
    )


def _is_mock_only_test(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    mock_asserts = real_asserts = 0
    for node in ast.walk(func):
        if isinstance(node, ast.Assert):
            is_mock = _references_mock_inspect(node)
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if isinstance(node.func, ast.Attribute) and name in MOCK_ASSERT_ATTRS:
                is_mock = True
            elif name.startswith("assert") or name in REAL_ASSERT_ATTRS:
                is_mock = _references_mock_inspect(node)
            else:
                continue
        else:
            continue
        mock_asserts += is_mock
        real_asserts += not is_mock
    return mock_asserts > 0 and real_asserts == 0


def _is_source_read_text(call: ast.Call) -> bool:
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "read_text"):
        return False
    return any(
        (isinstance(sub, ast.Attribute) and sub.attr == "__file__")
        or (
            isinstance(sub, ast.Constant)
            and isinstance(sub.value, str)
            and (sub.value.endswith(".py") or "python/loopsgl/" in sub.value)
        )
        for sub in ast.walk(call.func.value)
    )


def scan_source(source: bytes, path: str) -> dict[str, list[int]]:
    hits: dict[str, list[int]] = {rule: [] for rule in RULE_MESSAGES}
    tree = ast.parse(source, filename=path)
    in_tests = path.startswith(TEST_ONLY_PATHS)

    direct_scan_names: set[str] = set()
    if in_tests:
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in ("ast", "inspect"):
                for alias in node.names:
                    if (node.module, alias.name) in SOURCE_SCAN_CALLS:
                        direct_scan_names.add(alias.asname or alias.name)

        candidates = [
            item
            for node in tree.body
            for item in (node.body if isinstance(node, ast.ClassDef) else (node,))
        ]
        for func in candidates:
            if (
                isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef))
                and func.name.startswith("test_")
                and _is_mock_only_test(func)
            ):
                hits["mock_only"].append(func.lineno)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute):
            if fn.attr == "__new__" and not (
                isinstance(fn.value, ast.Call) and _call_name(fn.value) == "super"
            ):
                hits["dunder_new"].append(node.lineno)
            elif in_tests and (
                (isinstance(fn.value, ast.Name) and (fn.value.id, fn.attr) in SOURCE_SCAN_CALLS)
                or _is_source_read_text(node)
            ):
                hits["source_scan"].append(node.lineno)
        elif in_tests and isinstance(fn, ast.Name) and fn.id in direct_scan_names:
            hits["source_scan"].append(node.lineno)

    for lines in hits.values():
        lines.sort()
    return hits


def scanned(path: str) -> bool:
    return path.startswith(ALL_SCAN_PATHS) and path.endswith(".py")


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

    before = dict.fromkeys(RULE_MESSAGES, 0)
    for path in old_paths:
        try:
            hits = scan_source(git("show", f"{base}:{path}").stdout, path)
            for rule, lines in hits.items():
                before[rule] += len(lines)
        except SyntaxError:
            pass

    after = dict.fromkeys(RULE_MESSAGES, 0)
    sites: dict[str, list[str]] = {rule: [] for rule in RULE_MESSAGES}
    for path in new_paths:
        try:
            hits = scan_source((REPO_ROOT / path).read_bytes(), path)
        except SyntaxError as e:
            print(f"ERROR: cannot parse {path}: {e}")
            return 1
        for rule, lines in hits.items():
            after[rule] += len(lines)
            if lines:
                sites[rule].append(f"{path}: lines {', '.join(map(str, lines))}")

    failed = False
    for rule, (label, advice) in RULE_MESSAGES.items():
        if after[rule] > before[rule]:
            failed = True
            print(f"ERROR: this change raises {label} from {before[rule]} to {after[rule]}:")
            for line in sites[rule]:
                print(f"  {line}")
            print(f"{advice} If these came in with a merge of main, fetch main and rerun.")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
