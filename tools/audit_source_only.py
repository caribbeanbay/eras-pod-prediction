"""공개 전 코드 초안의 문법·의존성·민감 경로를 정적으로 검사한다.

프로젝트 모듈을 import하거나 실행하지 않는다. 이 패키지의 src/*.py와
configs/*.toml만 읽으며 DB·모델·결과·로그에는 접근하지 않는다.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import sys
import tomllib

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
    py_files = sorted((ROOT / "src").rglob("*.py"))
    toml_files = sorted((ROOT / "configs").glob("*.toml"))
    toml_files += sorted((ROOT / "src").rglob("*.toml"))
    available = {path.stem for path in py_files}
    missing, dependencies, findings = {}, set(), []
    for path in py_files + toml_files:
        relative = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8-sig")
        for name, pattern in PRIVATE_PATTERNS.items():
            for match in pattern.finditer(source):
                findings.append((relative, source.count("\n", 0, match.start()) + 1, name))
        if path.suffix == ".toml":
            tomllib.loads(source)
            continue
        tree = ast.parse(source, filename=relative, feature_version=(3, 11))
        compile(tree, relative, "exec")  # 컴파일만 수행하며 exec/import하지 않는다.
        for name, line in module_references(tree):
            if name in available or name in sys.stdlib_module_names or name == "__future__":
                continue
            if name.startswith(PROJECT_PREFIXES):
                missing.setdefault(name, []).append((relative, line))
            else:
                dependencies.add(name)
    print("정적 문법 검사: 통과 (Python 3.11 구문 기준; 실행 환경 호환성 미검증)")
    print("Python 소스 수:", len(py_files), "TOML 설정 수:", len(toml_files))
    print("프로젝트 import/학습/추론/자료 접근: 미수행")
    print("외부 모듈:", ", ".join(sorted(dependencies)))
    print("누락된 정적 로컬 의존성:", len(missing))
    for name, locations in sorted(missing.items()):
        print("누락 모듈:", name, "; 참조:", ", ".join(f"{p}:{n}" for p, n in locations))
    print("민감 경로·자격증명 패턴:", len(findings))
    for path, line, kind in findings:
        print("정적 검토 필요:", path, "행", line, "종류", kind)
    return 1 if missing or findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
