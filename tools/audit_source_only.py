"""Statically check the source package for syntax, dependencies, and sensitive paths.

Does not import or execute project modules. Reads only Python sources under src/
and TOML configurations under src/ and configs/, not databases, models, results, or logs.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys
import tomllib
from prepare_public_release import collect_sources

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_PATTERNS = {
    "personal_absolute_path": re.compile(r"(?:[A-Za-z]:[\\/]Users[\\/]|/home/[^\s'\"]+)"),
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
    # Ignore generated legacy copies: inspect only distributed, allowlisted code.
    payload = collect_sources(ROOT)
    py_files = [ROOT / name for name in payload if name.startswith("src/") and name.endswith(".py")]
    toml_files = [ROOT / name for name in payload if name.startswith(("src/", "configs/")) and name.endswith(".toml")]
    available = {path.stem for path in py_files}
    # Imports can also refer to namespaces in the restored source layout.
    for source in py_files:
        parts = source.relative_to(ROOT).parts
        if len(parts) > 2:
            available.add(parts[1])
    layout = json.loads(payload["tools/legacy_source_layout.json"])
    for entry in layout["files"]:
        parts = Path(entry["legacy_path"]).parts
        if len(parts) > 2 and entry["source_path"] in payload:
            available.add(parts[1])
    if "src/stage3_multirecord_v1_20261120/c_only/inputs.py" in payload:
        available.add("c_only")
    missing, dependencies, findings = {}, set(), []
    for path in py_files + toml_files:
        relative = path.relative_to(ROOT).as_posix()
        source = payload[relative].decode("utf-8-sig")
        for name, pattern in PRIVATE_PATTERNS.items():
            for match in pattern.finditer(source):
                findings.append((relative, source.count("\n", 0, match.start()) + 1, name))
        if path.suffix == ".toml":
            tomllib.loads(source)
            continue
        tree = ast.parse(source, filename=relative, feature_version=(3, 11))
        compile(tree, relative, "exec")  # Compile only; do not execute or import.
        for name, line in module_references(tree):
            if name in available or name in sys.stdlib_module_names or name == "__future__":
                continue
            if name.startswith(PROJECT_PREFIXES):
                missing.setdefault(name, []).append((relative, line))
            else:
                dependencies.add(name)
    print("Static syntax check: PASS (Python 3.11 grammar; runtime compatibility not verified)")
    print("Python sources:", len(py_files), "TOML configurations:", len(toml_files))
    print("Project imports, training, inference, and patient-data access: NOT_RUN")
    print("External modules:", ", ".join(sorted(dependencies)))
    print("Missing static local dependencies:", len(missing))
    for name, locations in sorted(missing.items()):
        print("Missing module:", name, "; references:", ", ".join(f"{p}:{n}" for p, n in locations))
    print("Sensitive-path or credential patterns:", len(findings))
    for path, line, kind in findings:
        print("Static review required:", path, "line", line, "category", kind)
    return 1 if missing or findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
