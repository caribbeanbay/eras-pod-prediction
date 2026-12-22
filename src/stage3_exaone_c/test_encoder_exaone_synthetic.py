"""실제 텍스트·모델·GPU를 열지 않고 청크, 시간 범위, 증빙 직렬화를 검사한다."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("encoder_exaone_tested", Path(__file__).with_name("encoder_exaone.py"))
exa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exa)


def fake_embedder():
    encoder = object.__new__(exa.Embedder)
    def token_ids(text, *, add_special_tokens, truncation, verbose):
        assert not add_special_tokens and not truncation and not verbose
        return {"input_ids": [int(v) for v in text.split()]}
    def chunk_vector(chunk):
        vector = np.zeros(exa.HIDDEN_SIZE, dtype=np.float32)
        vector[chunk[-1]] = 1
        return vector
    encoder.tokenizer = token_ids
    encoder.chunk_vector = chunk_vector
    return encoder


class TestEncoder(unittest.TestCase):
    def test_three_chunks_on_separate_days(self):
        encoder = fake_embedder()
        first = " ".join(["1"] * 512 + ["2"])
        days = ["", first, "", "3", "", "", ""]
        vec = encoder.embed_days([days])
        self.assertEqual(vec.shape, (1, 7, exa.HIDDEN_SIZE))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.all(vec[0,0] == 0))
        self.assertTrue(np.array_equal(vec[0,1], vec[0,2]))
        np.testing.assert_allclose(vec[0,1,1:4], [.5,.5,0])
        np.testing.assert_allclose(vec[0,6,1:4], [1/3,1/3,1/3])
        self.assertEqual(encoder.stats, {"tokens":514,"chunks":3,"full_chunks":1})

    def test_future_and_episodes_do_not_mix(self):
        encoder = fake_embedder()
        early = ("1","2","","","","","")
        later = ("1","2","","","","","3")
        zero = ("",)*7
        out = encoder.embed_days([early,later,zero])
        self.assertTrue(np.array_equal(out[0,:6],out[1,:6]))
        self.assertFalse(np.array_equal(out[0,6],out[1,6]))
        self.assertTrue(np.all(out[2] == 0))

    def test_incomplete_pod_axis_fails(self):
        with self.assertRaisesRegex(exa.EncoderError, "WRONG_POD_AXIS"):
            fake_embedder().embed_days([("1", "")])

    def test_receipt_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bench"/"receipt.json"
            exa.write_receipt(path, {"status":"OLD"})
            exa.write_receipt(path, {"status":"PASS"})
            self.assertEqual(json.loads(path.read_text()), {"status":"PASS"})

    def test_nonfinite_receipt_cannot_replace_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"receipt.json"
            exa.write_receipt(path, {"status":"OLD"})
            with self.assertRaises(ValueError):
                exa.write_receipt(path, {"value":float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"status":"OLD"})


if __name__ == "__main__":
    unittest.main()
