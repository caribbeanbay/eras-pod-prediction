"""Inspect allowlisted source syntax, imports, and sensitive literal patterns.

Research modules are not imported or executed. Only files approved by the
source-release manifest are read; study inputs and outputs are not inspected.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import sys
import tomllib

from prepare_public_release import PATTERNS, ReleaseError, collect_sources

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_PATTERNS = {
    "personal_absolute_path": PATTERNS["PERSONAL_ABSOLUTE_PATH"],
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "credential_token": re.compile(r"(?:sk-[A-Za-z0-9]{24,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})"),
    "email_literal": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
}
PROJECT_PREFIXES = ("p0_", "p1_", "p2_", "p3_", "clinical_", "xai_")


def module_references(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0], node.lineno
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "import_module" and node.args
              and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)):
            yield node.args[0].value.split(".")[0], node.lineno


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        payload = collect_sources(ROOT)
    except (ReleaseError, OSError, UnicodeError, SyntaxError, ValueError) as error:
        code = str(error) if isinstance(error, ReleaseError) else type(error).__name__
        print(f"[source.audit] status=INCOMPLETE code={code}")
        return 1
    py_files = sorted(name for name in payload if name.endswith(".py"))
    toml_files = sorted(name for name in payload if name.endswith(".toml"))
    available = {Path(name).stem for name in py_files}
    missing, dependencies, findings = {}, set(), []
    for relative in py_files + toml_files:
        source = payload[relative].decode("utf-8-sig")
        for name, pattern in PRIVATE_PATTERNS.items():
            for match in pattern.finditer(source):
                findings.append((relative, source.count("\n", 0, match.start()) + 1, name))
        if relative.endswith(".toml"):
            tomllib.loads(source)
            continue
        tree = ast.parse(source, filename=relative, feature_version=(3, 11))
        compile(tree, relative, "exec")  # Compile only; never execute or import.
        for name, line in module_references(tree):
            if name in available or name in sys.stdlib_module_names or name == "__future__":
                continue
            if name.startswith(PROJECT_PREFIXES):
                missing.setdefault(name, []).append((relative, line))
            else:
                dependencies.add(name)
    print("Static syntax: PASS (Python 3.11 grammar; runtime compatibility not tested)")
    print("Python source files:", len(py_files), "TOML configurations:", len(toml_files))
    print("Research imports, training, inference, and study-data access: NOT_RUN")
    print("External modules:", ", ".join(sorted(dependencies)))
    print("Missing statically named local dependencies:", len(missing))
    for name, locations in sorted(missing.items()):
        print("Missing module:", name, "; referenced at:", ", ".join(f"{p}:{n}" for p, n in locations))
    print("Sensitive literal pattern findings:", len(findings))
    for path, line, kind in findings:
        print("Review source:", path, "line", line, "kind", kind)
    return 1 if missing or findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
