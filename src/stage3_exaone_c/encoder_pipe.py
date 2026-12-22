"""같은 원내 서버의 두 Python 환경 사이에서 일별 본문과 임베딩을 교환한다."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys


# 한 요청에 한 응답. C=실행 계약, E=임베딩, V=연속 little-endian float32, !=고정 오류 코드.
HEADER = struct.Struct("!cQ")
PODS = 7
WIDTH = 5120
WORKER_ERRORS = frozenset({
    "AWQ_WORKER_CONTRACT_FAILED", "AWQ_WORKER_MODEL_LOAD_FAILED",
    "AWQ_WORKER_EMBEDDING_FAILED", "AWQ_WORKER_INVALID_VECTORS",
    "AWQ_PIPE_INVALID_DAYS", "AWQ_PIPE_PROTOCOL_ERROR",
})


class PipeError(RuntimeError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _send(stream, kind, payload):
    stream.write(HEADER.pack(kind, len(payload)))
    stream.write(payload)
    stream.flush()


def _read(stream, size):
    value = stream.read(size)
    if len(value) != size:
        raise PipeError("AWQ_PIPE_CLOSED")
    return value


def _check_days(days):
    if not (isinstance(days, (tuple, list)) and days and all(
        isinstance(episode, (tuple, list)) and len(episode) == PODS
        and all(isinstance(day, str) for day in episode) for episode in days
    )):
        raise PipeError("AWQ_PIPE_INVALID_DAYS")


class EncoderPipe:
    def __init__(self, awq_python):
        self.python = str(awq_python)
        self.process = None

    def __enter__(self):
        if self.process is not None:
            raise PipeError("AWQ_PIPE_ALREADY_OPEN")
        try:
            self.process = subprocess.Popen(
                [self.python, "-IB", str(Path(__file__).resolve())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                close_fds=True,
            )
        except OSError:
            raise PipeError("AWQ_WORKER_START_FAILED") from None
        return self

    def __exit__(self, exc_type, exc, tb):
        process = self.process
        try:
            if exc_type is not None and process.poll() is None:
                process.kill()
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            process.stdout.close()
            self.process = None

    def _exchange(self, kind, payload, expected_size=None):
        if self.process is None:
            raise PipeError("AWQ_PIPE_NOT_OPEN")
        try:
            _send(self.process.stdin, kind, payload)
            stream = self.process.stdout
            tag, size = HEADER.unpack(_read(stream, HEADER.size))
            if tag == b"!" and size <= 128:
                code = _read(stream, size).decode("ascii", errors="replace")
                raise PipeError(code if code in WORKER_ERRORS else "AWQ_PIPE_PROTOCOL_ERROR")
            if kind == b"C":
                if tag != b"C" or size > 65536:
                    raise PipeError("AWQ_PIPE_PROTOCOL_ERROR")
            elif tag != b"V" or size != expected_size:
                raise PipeError("AWQ_PIPE_PROTOCOL_ERROR")
            return _read(stream, size)
        except OSError:
            raise PipeError("AWQ_PIPE_IO_ERROR") from None

    def runtime_contract(self):
        try:
            contract = json.loads(self._exchange(b"C", b""))
        except (UnicodeError, ValueError):
            raise PipeError("AWQ_PIPE_PROTOCOL_ERROR") from None
        if not isinstance(contract, dict):
            raise PipeError("AWQ_PIPE_PROTOCOL_ERROR")
        return contract

    def embed_days(self, days):
        import numpy as np

        _check_days(days)
        # JSON의 이스케이프는 줄바꿈·빈 날짜·문서 순서를 보존한다.
        payload = json.dumps(days, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        raw = self._exchange(b"E", payload, len(days) * PODS * WIDTH * 4)
        values = np.frombuffer(raw, dtype="<f4").reshape(len(days), PODS, WIDTH)
        if not np.isfinite(values).all():
            raise PipeError("AWQ_WORKER_INVALID_VECTORS")
        return values.astype(np.float32, copy=False)


def serve(requests, responses):
    import numpy as np
    import encoder_exaone

    encoder = None
    while True:
        header = requests.read(HEADER.size)
        if not header:
            return 0
        error = "AWQ_PIPE_PROTOCOL_ERROR"
        try:
            kind, size = HEADER.unpack(header)
            if kind == b"C" and size == 0:
                error = "AWQ_WORKER_CONTRACT_FAILED"
                contract = encoder_exaone.runtime_contract()
                _send(responses, b"C", json.dumps(contract, allow_nan=False).encode("utf-8"))
                continue
            if kind != b"E":
                raise PipeError(error)
            days = json.loads(_read(requests, size))
            _check_days(days)
            if encoder is None:
                error = "AWQ_WORKER_MODEL_LOAD_FAILED"
                encoder = encoder_exaone.Embedder()
            error = "AWQ_WORKER_EMBEDDING_FAILED"
            vectors = encoder.embed_days(days)
            if (not isinstance(vectors, np.ndarray) or vectors.dtype != np.float32
                    or vectors.shape != (len(days), PODS, WIDTH) or not np.isfinite(vectors).all()):
                raise PipeError("AWQ_WORKER_INVALID_VECTORS")
            _send(responses, b"V", np.ascontiguousarray(vectors, dtype="<f4").tobytes())
            del days, vectors
        except Exception as exc:
            if isinstance(exc, PipeError) and exc.code in WORKER_ERRORS:
                error = exc.code
            _send(responses, b"!", error.encode("ascii"))
            return 2


if __name__ == "__main__":
    # 서드파티 라이브러리 출력은 통신 스트림으로 섞이지 않게 GPU 코드 import 전에 분리한다.
    with os.fdopen(os.dup(0), "rb") as requests, os.fdopen(os.dup(1), "wb") as responses:
        with open(os.devnull, "r+b") as quiet:
            for fd in (0, 1, 2):
                os.dup2(quiet.fileno(), fd)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        sys.exit(serve(requests, responses))
