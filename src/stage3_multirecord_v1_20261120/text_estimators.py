"""연구자 서버 전용. 동일 POD 텍스트를 사용하는 동결 임베딩 및 문자 n-gram 비교."""
import os
from pathlib import Path
import tempfile

import numpy as np

QWEN_ID = "Qwen/Qwen3-Embedding-0.6B"
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QWEN_CHUNK = 512
QWEN_BATCH = 4
LEARNERS = ("klue", "qwen", "tfidf")


def snapshots(days, indices, cutoffs):
    for i in indices:
        prefix = []
        for pod, value in enumerate(days[i][:int(cutoffs[i])+1]):
            if value:
                prefix.append(value)
            yield int(i), pod, "\n\n".join(prefix)


class FrozenEncoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from huggingface_hub import snapshot_download
        path = snapshot_download(QWEN_ID, revision=QWEN_REVISION, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left",
                                                      trust_remote_code=False)
        self.model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                               torch_dtype=torch.bfloat16, use_safetensors=True)
        if self.model.config.model_type != "qwen3" or self.model.config.hidden_size != 1024:
            raise ValueError("QWEN_CONFIGURATION_CHANGED")
        self.model.requires_grad_(False).eval().to("cuda")

    def embed_days(self, days):
        import torch
        import torch.nn.functional as F
        n = len(days)
        sums = np.zeros((n, 7, self.model.config.hidden_size), dtype=np.float32)
        counts = np.zeros((n, 7), dtype=np.int32)
        pending, positions = [], []
        report = dict(model=QWEN_ID, revision=QWEN_REVISION, chunk_limit=QWEN_CHUNK, payload_tokens=0,
                      emitted_tokens=0, max_day_tokens=0, chunks=0, truncated_tokens=0, pooling="last_nonpadding_l2")
        def flush():
            batch = self.tokenizer.pad({"input_ids": pending}, padding=True, return_tensors="pt").to(self.model.device)
            with torch.inference_mode():
                hidden = self.model(**batch, use_cache=False).last_hidden_state
                last = batch.attention_mask.shape[1] - 1 - batch.attention_mask.flip(1).long().argmax(1)
                features = F.normalize(hidden[torch.arange(len(pending), device=hidden.device), last].float(), dim=1)
            for (i, pod), vector in zip(positions, features.cpu().numpy(), strict=True):
                sums[i, pod] += vector
                counts[i, pod] += 1
            pending.clear()
            positions.clear()
        for i, texts in enumerate(days):
            for pod, text in enumerate(texts):
                if not text:
                    continue
                ids = self.tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
                report["payload_tokens"] += len(ids)
                report["max_day_tokens"] = max(report["max_day_tokens"], len(ids))
                # Qwen3 embedding document format has no query prompt or extra BOS/EOS.
                for start in range(0, len(ids), QWEN_CHUNK):
                    chunk = ids[start:start+QWEN_CHUNK]
                    positions.append((i,pod))
                    pending.append(chunk)
                    report["emitted_tokens"] += len(chunk)
                    report["chunks"] += 1
                    if len(pending) == QWEN_BATCH:
                        flush()
        if pending:
            flush()
        if report["payload_tokens"] != report["emitted_tokens"]:
            raise ValueError("QWEN_TOKEN_LOSS")
        # 누적 청크 평균. 빈 과거는 고정 영벡터.
        return (np.cumsum(sums, axis=1) / np.maximum(1, counts.cumsum(axis=1))[..., None]).astype("float32"), report


class FoldText:
    def __init__(self, learner, days, groups):
        from form_episodes import LAST_POD
        self.learner = learner
        self.days = days
        self.cutoffs = np.asarray([LAST_POD[g] for g in groups])
        self.embedding = None
        self.report = {"model": learner, "time_rule": "through_current_pod", "truncated_characters": 0,
                       "max_day_characters": max((len(t) for e in days for t in e), default=0),
                       "input_characters": sum(len(t) for e in days for t in e),
                       "ngram_range": [2, 5], "max_features_per_training_fold": 50000}
        if learner == "qwen":
            self.embedding, self.report = FrozenEncoder().embed_days(days)
        elif learner != "tfidf":
            raise ValueError("UNSUPPORTED_TEXT_ESTIMATOR")

    def matrix(self, indices, vectorizer):
        from scipy import sparse
        pairs = [(int(i), p) for i in indices for p in range(self.cutoffs[i]+1)]
        rows, pods = np.asarray(pairs).T
        time = np.eye(7, dtype="float32")[pods]
        if self.learner == "qwen":
            return np.column_stack((self.embedding[rows,pods], time)), rows, pods
        text = (s for _, _, s in snapshots(self.days, indices, self.cutoffs))
        # 한 번에 긴 코호트 전체의 누적 본문 사본을 보관하지 않는다.
        vectors = vectorizer.transform(text)
        return sparse.hstack((vectors, sparse.csr_matrix(time)),format="csr"), rows, pods

    def fit(self, indices, labels):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        vectorizer = None
        if self.learner == "tfidf":
            vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2,5), lowercase=False,
                                         max_features=50000, sublinear_tf=True, dtype=np.float32)
            try:
                vectorizer.fit(s for _,_,s in snapshots(self.days, indices, self.cutoffs))
            except ValueError as error:
                if "empty vocabulary" not in str(error):
                    raise
                # 훈련 fold의 어휘가 비면 모든 코호트의 텍스트 특징을 0으로 고정한다.
                vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2,5), vocabulary={"":0},
                                             lowercase=False, dtype=np.float32).fit([""])
        x, rows, _ = self.matrix(indices, vectorizer)
        clf = LogisticRegression(C=1., max_iter=1000, solver="liblinear", random_state=17)
        clf.fit(x, labels[rows], sample_weight=1./(self.cutoffs[rows]+1))
        return vectorizer, clf

    def predict(self, fitted, indices, mask):
        vectorizer, clf = fitted
        x, _, pods = self.matrix(indices, vectorizer)
        output = np.full(mask.shape, np.nan)
        local = np.repeat(np.arange(len(indices)), self.cutoffs[indices]+1)
        output[local,pods] = clf.predict_proba(x)[:,1]
        output[~mask] = np.nan
        if not np.array_equal(np.isfinite(output), mask):
            raise ValueError("TEXT_EVALUATION_MASK_CHANGED")
        return output


def save_fold(path, value):
    import joblib
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        joblib.dump(value, tmp, compress=3)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def load_fold(path, binding, fold):
    import joblib
    state = joblib.load(path)
    if state["binding"] != binding or state["fold"] != fold:
        raise ValueError("TEXT_FOLD_BINDING_CHANGED")
    return state["fitted"]
