import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from src.perception.audio import RATE, decode, segments


class AudioChecks(unittest.TestCase):
    def test_long(self):
        data = np.ones(65 * RATE, dtype=np.float32)
        parts = list(segments(data))
        self.assertTrue(all(len(p) <= 29 * RATE for p in parts))
        np.testing.assert_array_equal(np.concatenate(parts), data)

    def test_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "silence.wav"
            with self.assertRaises(ValueError):
                decode(p)
            with wave.open(str(p), "wb") as f:
                f.setparams((1, 2, RATE, 0, "NONE", "NONE"))
                f.writeframes(bytes(2 * RATE))
            with self.assertRaises(ValueError):
                decode(p)
            p.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                decode(p)
