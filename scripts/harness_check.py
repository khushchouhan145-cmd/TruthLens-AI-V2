"""TruthLens AI V2 Harness Invariant & Architecture Checker.

Feedback sensor aligned with OpenAI Harness Engineering & Antigravity IDE:
1. Verifies required harness guides (AGENTS.md, docs/, .agents/, pyproject.toml).
2. Enforces repository root hygiene (no stray debug/fix/test scripts).
3. Enforces module dependency boundaries via Python AST import inspection.
4. Enforces test isolation invariants in rag_engine/tests.py.
5. Runs Django system check (and full test suite when --with-tests is passed).
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path
from typing import Iterable

BASE_DIR = Path(__file__).resolve().parent.parent

REQUIRED_HARNESS_FILES = [
    "AGENTS.md",
    "pyproject.toml",
    "docs/architecture.md",
    "docs/conventions.md",
    "docs/harness.md",
    "docs/exec-plans/README.md",
    ".agents/rules/architecture-and-boundaries.md",
    ".agents/rules/django-rag-safety.md",
    ".agents/skills/verify-and-harness/SKILL.md",
    ".agents/skills/rag-pipeline-ops/SKILL.md",
]

FORBIDDEN_ROOT_GLOBS = [
    "debug_*.py",
    "fix_*.py",
    "repair_*.py",
    "test_*.py",
    "test.json",
]

# Layer dependency rules: mapping from source directory prefix -> forbidden imported top-level/dotted prefixes
FORBIDDEN_IMPORTS: dict[str, tuple[str, ...]] = {
    "news_storage": ("news_collector", "rag_engine", "core"),
    "news_collector": ("rag_engine", "core"),
    "core/nlp": ("django", "rag_engine", "news_storage", "news_collector", "core.views"),
}

IGNORED_DIR_NAMES = {".git", ".venv", ".kilo", "__pycache__", "migrations", "index"}


def _iter_python_files(root: Path) -> Iterable[Path]:
    """Yield project Python files excluding virtualenvs, migrations, and caches."""
    for path in root.rglob("*.py"):
        if any(part in IGNORED_DIR_NAMES for part in path.parts):
            continue
        yield path


def _extract_imports(py_file: Path) -> list[str]:
    """Return all imported module names from a Python file using AST."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    return imports


def check_required_files() -> list[str]:
    """Ensure all core harness documentation, rules, and skills exist."""
    errors: list[str] = []
    for rel_path in REQUIRED_HARNESS_FILES:
        if not (BASE_DIR / rel_path).is_file():
            errors.append(f"Missing required harness file: {rel_path}")
    return errors


def check_root_hygiene() -> list[str]:
    """Ensure no stray debug/fix/ad-hoc test scripts exist in the repo root."""
    errors: list[str] = []
    for pattern in FORBIDDEN_ROOT_GLOBS:
        for match in sorted(BASE_DIR.glob(pattern)):
            if match.is_file():
                errors.append(f"Stray file in repository root: {match.name} (move to scripts/ or remove)")
    return errors


def check_import_boundaries() -> list[str]:
    """Verify architectural layer dependency rules via AST import analysis."""
    errors: list[str] = []
    for area, forbidden_prefixes in FORBIDDEN_IMPORTS.items():
        area_dir = BASE_DIR / area
        if not area_dir.exists():
            continue
        for py_file in _iter_python_files(area_dir):
            rel = py_file.relative_to(BASE_DIR).as_posix()
            for mod in _extract_imports(py_file):
                # Test files may import django.test to integrate with manage.py test.
                if py_file.name == "tests.py" and (mod == "django" or mod.startswith("django.")):
                    continue
                if any(mod == prefix or mod.startswith(f"{prefix}.") for prefix in forbidden_prefixes):
                    errors.append(f"Boundary violation in {rel}: forbidden import '{mod}'")
    return errors


def check_test_isolation() -> list[str]:
    """Ensure TempIndexTestCase subclasses overriding setUp call super().setUp()."""
    tests_file = BASE_DIR / "rag_engine" / "tests.py"
    if not tests_file.is_file():
        return ["Missing rag_engine/tests.py"]

    tree = ast.parse(tests_file.read_text(encoding="utf-8"), filename=str(tests_file))
    errors: list[str] = []

    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        base_names = {
            base.id for base in node.bases if isinstance(base, ast.Name)
        }
        if "TempIndexTestCase" not in base_names:
            continue

        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "setUp":
                calls_super_setup = any(
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "setUp"
                    and isinstance(sub.func.value, ast.Call)
                    and isinstance(sub.func.value.func, ast.Name)
                    and sub.func.value.func.id == "super"
                    for sub in ast.walk(item)
                )
                if not calls_super_setup:
                    errors.append(
                        f"{node.name}.setUp() in rag_engine/tests.py must call super().setUp() for index isolation"
                    )
    return errors


def run_django_command(args: list[str]) -> int:
    """Run manage.py with the active Python interpreter."""
    cmd = [sys.executable, str(BASE_DIR / "manage.py"), *args]
    print(f"\n>>> Running: {' '.join(cmd)}")
    completed = subprocess.run(cmd, cwd=BASE_DIR)
    return completed.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TruthLens AI V2 harness invariant checks.")
    parser.add_argument(
        "--with-tests",
        action="store_true",
        help="Also run Django's test suite after structural checks pass.",
    )
    args = parser.parse_args()

    checks = [
        ("Harness Files", check_required_files),
        ("Root Hygiene", check_root_hygiene),
        ("Import Boundaries", check_import_boundaries),
        ("Test Isolation", check_test_isolation),
    ]

    all_errors: list[str] = []
    for label, fn in checks:
        errs = fn()
        status = "PASS" if not errs else "FAIL"
        print(f"[{status}] {label}")
        for err in errs:
            print(f"  - {err}")
        all_errors.extend(errs)

    if all_errors:
        print(f"\nHarness check failed with {len(all_errors)} issue(s).")
        return 1

    if run_django_command(["check"]) != 0:
        return 1

    if args.with_tests:
        if run_django_command(["test", "--verbosity=1"]) != 0:
            return 1

    print("\nAll harness checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
