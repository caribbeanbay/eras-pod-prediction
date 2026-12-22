"""원본 실행 전용 읽기 경로. 기존 Store.unit/bind/embedded_features 호출 금지."""
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import sys

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from driver import digest, manifest as gc_manifest, read
from frozen import match
from stats import COHORTS, check
from stage3_exaone_c.compare import EpisodeFeatures
from stage3_exaone_c.encoder_exaone import MODEL_ID, REVISION, HIDDEN_SIZE

REPLAY_ATOL = 2e-5
ENSEMBLE_ATOL = 1e-14
STAGES = ("development", *COHORTS)


def plain_file(path):
    check(path == path.resolve() and path.is_file(), "SOURCE_FILE_MISSING_OR_REDIRECTED")
    return path


class Receipts:
    """기존 G+C 생산자의 unit/file SHA 규약을 쓰되 상태 파일을 쓰지 않는다."""
    def __init__(self, path):
        self.path = path
        self.hashes = {}

    def file(self, unit, name):
        target = self.path/unit
        marker = plain_file(target/"complete.json")
        stamp = read(marker)
        check(stamp["unit"] == unit and name in stamp["files"], "UNIT_RECEIPT_MISMATCH")
        source = plain_file(target/name)
        observed = digest(source)
        check(observed == stamp["files"][name], "UNIT_FILE_DIGEST_CHANGED")
        key = str(source.relative_to(self.path))
        check(self.hashes.get(key,observed) == observed, "SOURCE_UNIT_CHANGED_DURING_READ")
        self.hashes[key] = observed
        self.hashes[str(marker.relative_to(self.path))] = digest(marker)
        return source


def gc_source(root, gc, cdir):
    check(read(gc/"state.json").get("status") == "COMPLETE", "GC_RUN_INCOMPLETE")
    plan = read(gc/"plan.json")
    check(plan == json.loads(json.dumps(gc_manifest(root,cdir))), "GC_INPUT_OR_PRODUCER_CHANGED")
    check(plan["c_run"] == cdir.name, "GC_C_RUN_CHANGED")
    archive = Receipts(gc)
    fit = read(archive.file("fit","fusion.json"))
    check(fit["status"] == "FROZEN" and fit["folds"] == list(range(5))
          and fit["features"] == ["structured_raw_logit","C_raw_logit"]
          and fit["fit_scope"] == "development_calibration_only", "GC_FUSION_PROTOCOL_CHANGED")
    replay = read(archive.file("preflight","reproduction.json"))
    check(replay["status"] == "MATCHED" and replay["probability_replay_atol"] == REPLAY_ATOL,
          "GC_REPLAY_PROTOCOL_CHANGED")
    for stage in COHORTS:
        archive.file(stage,"scores.npz")
        archive.file(stage,"metrics.json")
        for k in range(5):
            archive.file(f"replay_{stage}_{k}","raw.npz")
    for k in range(5):
        archive.file(f"head_{k}","head.pt")
    return archive


def classifier(path, expected_sha, experiment, k):
    from text_estimators import load_fold
    check(digest(plain_file(path)) == expected_sha, "EXAONE_CLASSIFIER_SHA_CHANGED")
    try:
        fitted = load_fold(path, experiment, k)
    except ValueError:
        check(False,"EXAONE_CLASSIFIER_FOLD_OR_BINDING_CHANGED")
    check(isinstance(fitted, LogisticRegression) and list(fitted.classes_) == [0,1]
          and fitted.n_features_in_ == HIDDEN_SIZE+7 and fitted.coef_.shape == (1,HIDDEN_SIZE+7)
          and fitted.intercept_.shape == (1,) and np.isfinite(fitted.coef_).all()
          and np.isfinite(fitted.intercept_).all(), "EXAONE_CLASSIFIER_SCHEMA_CHANGED")
    check(digest(path) == expected_sha,"EXAONE_CLASSIFIER_CHANGED_DURING_LOAD")
    check((fitted.C, fitted.solver, fitted.max_iter, fitted.random_state) == (1.0,"liblinear",1000,17),
          "EXAONE_CLASSIFIER_SETTINGS_CHANGED")
    return fitted


def exaone_source(root, source, cdir):
    completed = read(plain_file(source/"complete.json"))
    check(completed == {"status":"COMPLETE","cohorts":list(COHORTS)}, "EXAONE_RUN_INCOMPLETE")
    plan = read(plain_file(source/"plan.json"))
    cfg = plan["encoder_contract"]
    check(plan["reference_run"] == cdir.name and plan["c_plan"] == digest(cdir/"plan.json")
          and plan["c_training"] == digest(cdir/"train/complete.json")
          and plan["model"] == cfg["model_id"] == MODEL_ID and plan["revision"] == cfg["revision"] == REVISION
          and cfg["embedding_dim"] == HIDDEN_SIZE and cfg["pod_count"] == 7 and cfg["chunk_tokens"] == 512
          and cfg["document_format"] == "C_daily_string_without_prompt_or_added_special_tokens"
          and cfg["pooling"] == "last_token_l2_then_cumulative_mean_of_all_chunks"
          and plan["learner"] == "frozen_cumulative_embeddings_pod_logistic"
          and plan["input_transport"] == "local_pipe_v1", "EXAONE_PLAN_MISMATCH")
    exsrc = root/"src/stage3_exaone_c"
    check(plan["sources"] == {f:digest(exsrc/f) for f in ("compare.py","compare_split.py","encoder_pipe.py")}
          and cfg["encoder_sha256"] == digest(exsrc/"encoder_exaone.py")
          and plan["estimator_source"] == digest(root/"src/stage3_multirecord_v1_20261120/text_estimators.py"),
          "EXAONE_PRODUCER_CHANGED")
    check(plan["reader_python"] == sys.version.split()[0] and all(
        version(p) == v for p,v in plan["reader_packages"].items()), "EXAONE_READER_VERSION_CHANGED")
    train = plain_file(source/"train/complete.json")
    receipt = read(train)
    check(receipt["experiment"] == plan and len(receipt["weights"]) == 5
          and len(set(receipt["weights"])) == 5, "EXAONE_TRAIN_RECEIPT_CHANGED")
    models = [classifier(source/"train"/f"fold_{k}.joblib", h, plan, k) for k,h in enumerate(receipt["weights"])]
    for stage in COHORTS:
        dest = source/stage
        check(read(plain_file(dest/"complete.json")) == {
            "binding":{"training":digest(train), "c_evaluation":digest(cdir/stage/"aggregate.json")},
            "aggregate":digest(plain_file(dest/"aggregate.json")), "predictions":digest(plain_file(dest/"predictions.npz"))},
            "EXAONE_EVALUATION_RECEIPT_CHANGED")
    return models


class Blocks:
    """원래 16개 수술 단위로 검증한다. 전체 임베딩 배열을 합치지 않는다."""
    def __init__(self, source, stage, axis, n, width=HIDDEN_SIZE):
        self.folder = source/"internal_embeddings"/stage
        self.n, self.width = n, width
        bound = read(plain_file(self.folder/"binding.json"))
        check(n > 0 and bound == dict(axis=axis,rows=n,width=width,block=16,
                                      experiment=digest(plain_file(source/"plan.json"))),
              "EMBEDDING_AXIS_OR_PLAN_CHANGED")
        self.receipts = []
        for start in range(0,n,16):
            block = self.folder/f"block_{start:06d}"
            marker = read(plain_file(block/"complete.json"))
            stop = min(start+16,n)
            check(set(marker) == {"start","stop","sha256"} and (marker["start"],marker["stop"]) == (start,stop),
                  "EMBEDDING_BLOCK_RANGE_CHANGED")
            self.receipts.append((start,stop,marker["sha256"]))
        check({p.name for p in self.folder.glob("block_*")} == {f"block_{a:06d}" for a,_,_ in self.receipts},
              "EMBEDDING_BLOCK_SET_CHANGED")

    def stream(self):
        for a,b,h in self.receipts:
            path = plain_file(self.folder/f"block_{a:06d}"/"vectors.npy")
            data = path.read_bytes()
            check(sha256(data).hexdigest() == h,"EMBEDDING_BLOCK_SHA_CHANGED")
            value = np.load(BytesIO(data),allow_pickle=False)
            check(value.shape == (b-a,7,self.width) and value.dtype == np.float32
                  and np.isfinite(value).all(), "INVALID_SAVED_EMBEDDING")
            yield a,b,value


def fold_grid(backend, classifier, rows):
    x, episode, pod = backend.matrix(rows)
    check(list(classifier.classes_) == [0,1], "FAILURE_CLASS_CHANGED")
    logits = classifier.decision_function(x)
    prob = classifier.predict_proba(x)[:,1]
    check(logits.shape == prob.shape == pod.shape and np.isfinite(logits).all(), "INVALID_EXAONE_LOGIT")
    match(expit(logits), prob, "DECISION_PROBABILITY_MISMATCH", ENSEMBLE_ATOL)
    grid = np.full((len(backend.cutoffs),7),np.nan)
    grid[episode,pod] = logits
    return grid


def embedded_logits(blocks, groups, models, cal_folds=None):
    # At development each episode is used by exactly its calibration head.
    n = len(groups)
    result = np.full((1 if cal_folds is not None else 5,n,7),np.nan)
    for a,b,values in blocks.stream():
        features = EpisodeFeatures(values,groups[a:b])
        for k, fitted in enumerate(models):
            rows = np.arange(b-a) if cal_folds is None else np.flatnonzero(cal_folds[a:b] == (k+1)%5)
            if len(rows):
                grid = fold_grid(features,fitted,rows)
                result[0 if cal_folds is not None else k, a+rows] = grid[rows]
    return result


def neutral(logits, mask):
    check(mask.dtype == bool and mask.shape == logits.shape and np.isfinite(logits[mask]).all()
          and not np.isinf(logits).any(), "LOGIT_MASK_MISMATCH")
    return np.where(mask,logits,0.)
