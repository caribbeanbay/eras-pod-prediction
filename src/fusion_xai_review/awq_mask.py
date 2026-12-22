"""Offline EXAONE worker. Native pooling reads the last token of an unpadded chunk."""
from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EX = HERE.parent / "stage3_exaone_c"
sys.path.insert(0, str(EX))
from encoder_pipe import HEADER, _read, _send
import encoder_exaone as native

FAMILIES = ("OPERATION", "INPATIENT_INITIAL", "INPATIENT_PROGRESS", "OUTPATIENT_INITIAL", "OUTPATIENT_PROGRESS")
WIDTH = native.HIDDEN_SIZE
METHOD = "remove_source_documents_then_native_tokenize_512_last_token_L2_cumulative_mean"


def variants(parts, encoder, record_types, chunk_vector, saved=None):
    import numpy as np
    n = len(parts)
    all_types = (None, *record_types)
    vectors = np.zeros((len(all_types), n, 7, WIDTH), np.float32)
    exposed = np.zeros((len(record_types), n, 7), bool)
    if saved is not None and (saved.shape!=(n,7,WIDTH) or saved.dtype!=np.float32 or not np.isfinite(saved).all()):
        raise ValueError("ORIGINAL_EMBEDDING_AXIS_CHANGED")
    for i, days in enumerate(parts):
        if len(days) != 7:
            raise ValueError("POD_COUNT")
        # One run contract, one episode. Native positions restart at zero, no padding,
        # implicit all-one attention. Key is the entire token sequence in original order.
        vector = lru_cache(maxsize=None)(chunk_vector)
        total = np.zeros((len(all_types), WIDTH), np.float32)
        counts = np.zeros(len(all_types), np.int64)
        for d, docs in enumerate(days):
            if any(s not in record_types or not isinstance(t,str) or not t for s,t in docs):
                raise ValueError("DOCUMENT_SOURCE_INVALID")
            full = "\n\n".join(t for _,t in docs)
            tokens = encoder.tokenizer(full, add_special_tokens=False, truncation=False,
                                       return_offsets_mapping=True, verbose=False)
            ids = tuple(tokens["input_ids"])
            owners = set()
            offset = 0
            spans = []
            for s,t in docs:
                spans.append((offset,offset+len(t),s))
                offset += len(t)+2
            j = 0
            if len(ids) != len(tokens["offset_mapping"]):
                raise ValueError("TOKEN_OFFSET_COUNT")
            for a,b in tokens["offset_mapping"]:
                if not 0 <= a < b <= len(full):
                    raise ValueError("TOKEN_OFFSET_INVALID")
                while j < len(spans) and spans[j][1] <= a:
                    j += 1
                q = j
                while q < len(spans) and spans[q][0] < b:
                    owners.add(spans[q][2])
                    q += 1
            def chunks(seq):
                return [vector(seq[k:k+512]) for k in range(0,len(seq),512)]
            original = chunks(ids) if saved is None else []
            count = (len(ids)+511)//512
            prev = counts[0]
            if saved is not None:
                # V[d] is the cumulative mean over all chunks through day d.
                day_sum = saved[i,d] * float(prev+count) - (saved[i,d-1] * float(prev) if d else 0.)
                if not count and not np.array_equal(saved[i,d],saved[i,d-1] if d else np.zeros(WIDTH,np.float32)):
                    raise ValueError("EMPTY_DAY_EMBEDDING_CHANGED")
            for m,s in enumerate(all_types):
                pieces = original
                if s not in owners and saved is not None:
                    total[m] += day_sum
                    counts[m] += count
                    if m==0 or not exposed[m-1,i,:d].any():
                        vectors[m,i,d] = saved[i,d]
                    elif counts[m]:
                        vectors[m,i,d] = total[m]/counts[m]
                    continue
                if s in owners:
                    exposed[m-1,i,d] = True
                    changed = "\n\n".join(t for family,t in docs if family != s)
                    seq = tuple(encoder.tokenizer(changed, add_special_tokens=False, truncation=False,
                                                  verbose=False)["input_ids"]) if changed else ()
                    pieces = chunks(seq)
                for z in pieces:
                    total[m] += z
                counts[m] += len(pieces)
                if counts[m]:
                    vectors[m,i,d] = total[m]/counts[m]
        vector.cache_clear()
    return vectors, np.logical_or.accumulate(exposed,axis=2)


def serve(inp,out):
    import numpy as np
    model = None
    checked_modes = set()
    while True:
        header = inp.read(HEADER.size)
        if not header:
            return
        tag,size = HEADER.unpack(header)
        if tag == b"C" and not size:
            _send(out,b"C",json.dumps(native.runtime_contract()).encode())
            continue
        if tag != b"X":
            raise ValueError("REQUEST_TYPE")
        parts, mode = json.loads(_read(inp,size))
        tag,length = HEADER.unpack(_read(inp,HEADER.size))
        if tag!=b"B" or length!=len(parts)*7*WIDTH*4:
            raise ValueError("ORIGINAL_EMBEDDING_AXIS_CHANGED")
        saved = np.frombuffer(_read(inp,length),"<f4").reshape(len(parts),7,WIDTH)
        if model is None:
            model = native.Embedder()
        sources = FAMILIES if mode == "physician" else ("NURSING", *FAMILIES)
        if mode not in checked_modes:
            index = next((i for i,episode in enumerate(parts) if any(episode)),None)
            if index is not None:
                days = ["\n\n".join(text for _,text in d) for d in parts[index]]
                control = model.embed_days([days])[0]
                if not np.allclose(control,saved[index],atol=2e-5,rtol=0):
                    raise ValueError("NATIVE_UNMASKED_CONTROL_CHANGED")
                checked_modes.add(mode)
        v, used = variants(parts,model,sources,model.chunk_vector,saved)
        if not np.isfinite(v).all():
            raise ValueError("NONFINITE_EMBEDDING")
        _send(out,b"V",v.astype("<f4",copy=False).tobytes())
        _send(out,b"U",used.tobytes())


@contextmanager
def worker(python, expected):
    import numpy as np
    from stats import check
    with subprocess.Popen([str(python),"-IB",str(Path(__file__).resolve())], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
        def receive(tag, size=None):
            actual, length = HEADER.unpack(_read(proc.stdout, HEADER.size))
            check(actual == tag and (length == size if size is not None else length <= 65536),
                  "AWQ_RESPONSE_CHANGED")
            return _read(proc.stdout,length)
        try:
            _send(proc.stdin,b"C",b"")
            check(json.loads(receive(b"C")) == expected, "AWQ_RUNTIME_CHANGED")
            def encode(parts, mode, saved):
                n = len(parts)
                s = 5 if mode == "physician" else 6
                _send(proc.stdin,b"X",json.dumps([parts,mode],ensure_ascii=False).encode())
                _send(proc.stdin,b"B",np.ascontiguousarray(saved,dtype="<f4").tobytes())
                v = np.frombuffer(receive(b"V",(s+1)*n*7*WIDTH*4),"<f4").reshape(s+1,n,7,WIDTH)
                u = np.frombuffer(receive(b"U",s*n*7),np.bool_).reshape(s,n,7)
                check(np.isfinite(v).all(), "AWQ_NONFINITE")
                return v,u
            yield encode
        finally:
            proc.stdin.close()
            if sys.exc_info()[0] is not None:
                proc.kill()


if __name__ == "__main__":
    with os.fdopen(os.dup(0),"rb") as requests, os.fdopen(os.dup(1),"wb") as responses:
        with open(os.devnull,"r+b") as quiet:
            for fd in (0,1,2):
                os.dup2(quiet.fileno(),fd)
        serve(requests,responses)
