"""G+C 단독 CI: 원 집계의 순수 계산 함수와 고정 예측만 사용하는 서버용 보완 계산."""

import __future__
import ast
from contextlib import redirect_stdout
import hashlib
import io
import math
from pathlib import Path
from types import SimpleNamespace


METRICS = ("failure_auroc", "failure_average_precision", "brier_score")
ALL_METRICS = METRICS + ("calibration_intercept_in_large", "calibration_slope")
PANELS = (("DG_PPG", 2), ("TG_PG", 3), ("TG_PG", 4))


def _functions(path, names, signature, globals_, literal_contract=None):
    """검토한 함수 본문만 사용한다. 원 모듈의 import/CLI/학습 진입점은 실행하지 않는다."""
    if path.resolve() != path or not path.is_file():
        raise ValueError("BOOTSTRAP_SOURCE_UNAVAILABLE")
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    if any(name not in functions for name in names):
        raise ValueError("BOOTSTRAP_SOURCE_CHANGED")
    nodes = [functions[name] for name in names]
    text = "\n".join(ast.get_source_segment(source, node) for node in nodes)
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != signature:
        raise ValueError("BOOTSTRAP_SOURCE_CHANGED")
    if literal_contract:
        for key, expected in literal_contract.items():
            assignments = [node.value for node in tree.body if isinstance(node, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == key for t in node.targets)]
            if len(assignments) != 1 or ast.literal_eval(assignments[0]) != expected:
                raise ValueError("BOOTSTRAP_POLICY_CHANGED")
    code = compile(ast.Module(body=nodes, type_ignores=[]), "<verified_metric_functions>", "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    env = dict(globals_)
    exec(code, env)
    return SimpleNamespace(**{name: env[name] for name in names}, **(literal_contract or {}))


def _load_backend(root):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    src = Path(root).resolve() / "src"
    stats = _functions(
        src / "multirecord_compare" / "stats.py", ("check", "support", "draws", "interval", "performance", "paired_test"),
        "b9b9072951b1ca79f9512c4e45bd1994654ce846384db112cc9cfd5de7b53828",
        {"np": np, "Contract": ValueError, "PANELS": PANELS, "METRICS": METRICS, "AP": METRICS[1],
         "CONTRASTS": (("C", "A"), ("G+C", "G+A"))},
        {"PANELS": PANELS, "METRICS": METRICS, "CONTRASTS": (("C", "A"), ("G+C", "G+A"))},
    )
    policy = _functions(
        src / "p3_stage2_structured_dynamic_temporal_validation_v3_1.py", ("patient_cluster_bootstrap_suite",),
        "1efab1aa46f051fe1805f7ee78b8f5d4568341a77e4afbed2a2a76c269256c48",
        {"np": np, "pd": pd, "math": math, "Stage2TemporalBlocked": ValueError, "METRIC_NAMES": ALL_METRICS},
        {"N_BOOTSTRAP": 2000, "MIN_VALID_BOOTSTRAP": 1900, "MIN_CELL_COUNT": 10,
         "BOOTSTRAP_SEED": 20260830, "METRIC_NAMES": ALL_METRICS},
    )
    backend = _functions(
        src / "p3_stage1_temporal_validation_v2.py", ("_binary_domain", "_single_metric", "_ci"),
        "c6ef8936196772cbec863a9439a4eda36b5a45418d740b7caa58c2a5ea730da5",
        {"np": np, "math": math, "PreflightBlocked": ValueError, "roc_auc_score": roc_auc_score,
         "average_precision_score": average_precision_score, "brier_score_loss": brier_score_loss},
    )
    return stats, policy, backend


def gc_bootstrap_rows(root, cohort, y, ids, groups, a, gc, g_a=None):
    """호출자가 평가 축과 점수의 묶음을 확인한 뒤 넘긴다. 반환 형식은 원 metrics.json 행과 같다."""
    import numpy as np
    import pandas as pd

    y, ids, groups, a, gc = map(np.asarray, (y, ids, groups, a, gc))
    if cohort not in ("validation", "test") or y.ndim != 1 or not len(y):
        raise ValueError("BOOTSTRAP_INPUT_INVALID")
    if groups.shape != y.shape or ids.shape != y.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("BOOTSTRAP_AXIS_INVALID")
    if pd.isna(ids).any() or not np.isin(groups, ("DG_PPG", "TG_PG")).all():
        raise ValueError("BOOTSTRAP_AXIS_INVALID")
    if a.shape != (len(y), 7):
        raise ValueError("BOOTSTRAP_GRID_INVALID")
    scores = {"A": a, "G+C": gc}
    if g_a is not None:
        scores["G+A"] = np.asarray(g_a)
    mask = np.isfinite(a)
    for arr in scores.values():
        if arr.shape != a.shape:
            raise ValueError("BOOTSTRAP_GRID_INVALID")
        if not np.array_equal(np.isfinite(arr), mask):
            raise ValueError("BOOTSTRAP_MASK_MISMATCH")
        if np.isinf(arr).any() or ((arr < 0) | (arr > 1)).any():
            raise ValueError("BOOTSTRAP_SCORE_INVALID")
    stats, policy, backend = _load_backend(root)
    # G+A가 주어지면 원래 짝행의 공개·억제 상태도 다시 확인할 수 있다.
    # 전체 환자로 draw한 뒤 수술군·POD별로 제한하는 원 순서를 유지한다.
    with redirect_stdout(io.StringIO()):
        rows = stats.performance(cohort, y, ids, groups, scores, policy, backend)
    refs = (None,) if g_a is None else (None, "G+A")
    return [row for row in rows if row["model"] == "G+C" and row["reference"] in refs]
