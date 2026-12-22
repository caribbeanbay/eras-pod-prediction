"""기존 C 환경에서 입력을 검증·평가하고 전용 AWQ 환경에서 임베딩을 계산한다."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import compare
import encoder_exaone
import encoder_pipe
from run_diagnostics import with_diagnostics


RUN_NAME = "exaone32_c01_split"
REFERENCE_RUN = "ac_pod01"


def run_split(args, root, out, emit):
    compare.require(args.run_name == RUN_NAME and args.reference_run == REFERENCE_RUN, "WRONG_SPLIT_RUN")
    research_env = (root / ".venv").resolve()
    compare.require(Path(sys.prefix).resolve() == research_env, "USE_ORIGINAL_C_READER_ENV")
    worker_python = root / ".venv-exaone-awq-cu128" / "bin" / "python"
    compare.require(worker_python.is_file(), "AWQ_PYTHON_MISSING")
    sys.path.insert(0, str(root / "src" / "stage3_multirecord_v1_20261120"))
    import train
    train.configure_runtime(root)
    from c_only.pipeline import bind, publish, read, signature, verify_stage
    from catalog import load_final
    from evaluation_contract import checkpoint_digest
    from matrix_run import claim
    from text_estimators import __file__ as estimator_source

    reference = compare.safe_directory(root, "stage3_pod_c", REFERENCE_RUN)
    gpu_dir = root / "outputs" / "stage3_multirecord_matrix_v6"
    gpu_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with claim(gpu_dir/"matrix-gpu.lock"), claim(out.parent/("."+RUN_NAME+".lock")), encoder_pipe.EncoderPipe(worker_python) as worker:
        emit("VERIFY_AWQ_BENCHMARK")
        # GPU 점검·임베딩은 동일 자식에서 실행하고, 두 프로세스가 공유하는 인코더 소스도 대조한다.
        contract = compare.benchmark_contract(args.benchmark, SimpleNamespace(
            runtime_contract=worker.runtime_contract, __file__=encoder_exaone.__file__))
        plan = read(reference/"plan.json")
        compare.require(plan["root"] == str(root) and plan["run"] == REFERENCE_RUN
                        and plan["protocol"] == "pod_c_v1" and plan["code"] == signature(root)
                        and plan["nursing"] == "historical_daily_text" and plan["clock_features"] is False,
                        "C_SOURCE_OR_PLAN_CHANGED")
        compare.require(Path(plan["python"]).parent.parent.resolve() == research_env, "C_READER_PYTHON_CHANGED")
        rules, digest = load_final(Path(plan["approved"]))
        compare.require(rules and digest == plan["approval_digest"], "C_APPROVED_FIELDS_CHANGED")
        verify_stage(reference, "train", plan)
        config, manifest = train.load_baseline(root, Path(plan["baseline"]))
        binding = read(reference/"development_binding.json")
        config_hash = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        compare.require(binding["c_source"] == plan["code"] and binding["development"] == manifest["input_digest"]
                        and binding["baseline_source"] == manifest["source_digest"] and binding["approved"] == digest
                        and binding["config_sha256"] == config_hash, "C_DEVELOPMENT_BINDING_CHANGED")
        exp = {
            "reference_run": REFERENCE_RUN, "c_training": checkpoint_digest(reference/"train"/"complete.json"),
            "c_plan": checkpoint_digest(reference/"plan.json"), "model": encoder_exaone.MODEL_ID,
            "revision": encoder_exaone.REVISION, "encoder_contract": contract,
            "learner": "frozen_cumulative_embeddings_pod_logistic", "input_transport": "local_pipe_v1",
            "estimator_source": checkpoint_digest(Path(estimator_source)),
            "sources": {Path(p).name: checkpoint_digest(Path(p))
                        for p in (__file__, compare.__file__, encoder_pipe.__file__)},
            "reader_python": sys.version.split()[0],
            "reader_packages": {p: version(p) for p in ("pandas", "numpy", "torch", "transformers",
                                "huggingface-hub", "scikit-learn", "tokenizers", "joblib", "scipy", "safetensors")},
        }
        out.mkdir(mode=0o700, exist_ok=True)
        bind(out/"plan.json", exp)
        emit("VERIFY_DEVELOPMENT", reader="ORIGINAL_C_ENV")
        dev, frame = train.load_development(config, manifest)
        del frame
        emit("DEVELOPMENT_INPUT_VERIFIED")
        def encoder_factory():
            return worker
        trained = compare.fit_folds(out, dev, config, rules, binding, exp, emit, encoder_factory, encoder_exaone.HIDDEN_SIZE)
        del dev
        for cohort in compare.COHORTS:
            emit("VERIFY_" + cohort.upper())
            compare.evaluate(out, reference, plan, config, manifest, rules, trained, cohort,
                             emit, encoder_factory, encoder_exaone.HIDDEN_SIZE)
        publish(out/"complete.json", {"status": "COMPLETE", "cohorts": list(compare.COHORTS)})
        emit("COMPLETE")


def run(args, root, out, emit):
    try:
        return run_split(args, root, out, emit)
    except encoder_pipe.PipeError as exc:
        raise compare.CheckError(exc.code) from None


if __name__ == "__main__":
    # 기존 실행기의 인수 처리, 표준출력 격리 및 집계 공개 함수를 그대로 사용한다.
    compare.run = with_diagnostics(run)
    try:
        sys.exit(compare.main())
    except Exception as exc:
        print(json.dumps({"stage": "INCOMPLETE", "code": compare.safe_error(exc)}))
        sys.exit(2)
