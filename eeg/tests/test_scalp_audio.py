import csv
from pathlib import Path
import struct
import tempfile
import unittest
import wave

import numpy as np

from eeg.scalp_audio import load_montage, render_wav, write_mapping_csv


class ScalpAudioTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def montage(self, reference_only=False, colocated=False):
        path = self.root / "montage.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["channel", "x_mm", "y_mm", "z_mm", "role"])
            for i in range(28):
                name = "Cz" if i == 0 and not reference_only else f"E{i:02}"
                writer.writerow([name, 0 if colocated else i + int(reference_only), 0, 0, "signal"])
            if reference_only:
                writer.writerow(["Cz", 0, 0, 0, "reference"])
        return load_montage(path, "Cz")

    def activity(self, data, path="activity.bin"):
        data = np.asarray(data, dtype="<f8")
        target = self.root / path
        with target.open("wb") as handle:
            handle.write(struct.pack("<8sII", b"RINGSEGA", data.shape[0], data.shape[1]))
            handle.write(data.tobytes())
        return target

    def samples(self, path):
        with wave.open(str(path), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            return wav.getframerate(), np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")

    def test_montage_reference_and_fixed_global_normalization(self):
        montage = self.montage()
        self.assertEqual(montage.channels[:2], ["Cz", "E01"])
        self.assertEqual(montage.reference, "Cz")
        np.testing.assert_array_equal(montage.distances_mm, np.arange(28))
        np.testing.assert_allclose(montage.offsets_normalized, np.arange(28) / 27)
        self.assertEqual(montage.dmax_mm, 27)
        reference_only = self.montage(reference_only=True)
        self.assertEqual(len(reference_only.channels), 28)
        self.assertNotIn("Cz", reference_only.channels)
        self.assertEqual(reference_only.channels[0], "E00")
        np.testing.assert_array_equal(reference_only.distances_mm, np.arange(1, 29))
        self.assertEqual(reference_only.dmax_mm, 28)
        self.assertTrue(np.all(self.montage(colocated=True).offsets_normalized == 0))

    def test_mapping_shared_carrier_and_symmetric_cents(self):
        montage = self.montage()
        rows = montage.mapping(carrier_hz=220, spread_cents=50)
        self.assertEqual({r["carrier_hz"] for r in rows}, {220.0})
        self.assertEqual(rows[0]["lower_hz"], 220.0)
        self.assertEqual(rows[0]["upper_hz"], 220.0)
        self.assertAlmostEqual(rows[-1]["lower_hz"] * rows[-1]["upper_hz"], 220 ** 2)
        self.assertAlmostEqual(1200 * np.log2(rows[-1]["upper_hz"] / 220), 50)
        path = self.root / "mapping.csv"
        write_mapping_csv(montage, path)
        with path.open(newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 28)

    def test_silence_zero_rows_and_audio_rates(self):
        montage = self.montage()
        for frames, rate in [(0, 44100), (12, 48000)]:
            src = self.activity(np.zeros((frames, 28)))
            out = self.root / "silence.wav"
            report = render_wav(src, montage, out, sample_rate_hz=rate)
            actual_rate, samples = self.samples(out)
            self.assertEqual(actual_rate, rate)
            self.assertEqual(len(samples), ((frames + 1) * rate + 999) // 1000)
            self.assertTrue(np.all(samples == 0))
            self.assertEqual(report.raw_peak, 0)
            self.assertEqual(report.pcm_peak, 0)

    def test_exact_zero_offset_tone_and_interpolated_envelope(self):
        montage = self.montage()
        data = np.zeros((20, 28)); data[:, 0] = 1
        out = self.root / "tone.wav"
        report = render_wav(self.activity(data), montage, out, chunk_frames=3)
        rate, actual = self.samples(out)
        t = np.arange(len(actual)) / rate
        envelope = np.maximum(0, np.minimum(1, np.minimum(t * 1000, 21 - t * 1000)))
        mix = envelope * np.sin(2 * np.pi * 220 * t)
        expected = np.rint(mix / np.max(np.abs(mix)) * (32767 * .95)).astype(np.int16)
        np.testing.assert_allclose(actual, expected, atol=1)
        self.assertEqual(report.pcm_peak, 31129)

    def test_detuned_concurrent_channels_silent_gap_and_chunk_invariance(self):
        montage = self.montage()
        data = np.zeros((120, 28))
        data[:20, 0] = 1; data[78:100, 0] = 1
        data[5:110, 27] = .3
        src = self.activity(data)
        out = self.root / "mixed.wav"; other = self.root / "mixed-other.wav"
        render_wav(src, montage, out, chunk_frames=7)
        render_wav(src, montage, other, chunk_frames=1000)
        self.assertEqual(out.read_bytes(), other.read_bytes())
        rate, actual = self.samples(out)
        t = np.arange(len(actual)) / rate
        knots = np.vstack((np.zeros(28), data, np.zeros(28)))
        a = np.interp(t * 1000, np.arange(len(knots)), knots[:, 0])
        b = np.interp(t * 1000, np.arange(len(knots)), knots[:, 27])
        ratio = 2 ** (50 / 1200)
        mix = a * np.sin(2 * np.pi * 220 * t) + b * .5 * (
            np.sin(2 * np.pi * 220 / ratio * t) + np.sin(2 * np.pi * 220 * ratio * t))
        expected = np.rint(mix / np.max(np.abs(mix)) * (32767 * .95)).astype(np.int16)
        np.testing.assert_allclose(actual, expected, atol=1)

    def test_amplitude_scale_preserved_before_common_gain(self):
        montage = self.montage()
        base = np.zeros((10,28)); base[:,0] = 1
        outputs = []
        for scale in (1.0, 1e-200, 1e200):
            out = self.root / f"scale-{scale}.wav"
            report = render_wav(self.activity(base * scale), montage, out)
            self.assertTrue(np.isfinite(report.raw_peak))
            outputs.append(self.samples(out)[1])
        np.testing.assert_array_equal(outputs[0], outputs[1])
        np.testing.assert_array_equal(outputs[0], outputs[2])

    def test_invalid_activity_and_parameters_rejected_without_replacing_output(self):
        montage = self.montage()
        out = self.root / "existing.wav"; out.write_bytes(b"preserve")
        for bad in (float("nan"), float("inf"), -1.0):
            data = np.zeros((1, 28)); data[0, 1] = bad
            with self.assertRaises(ValueError):
                render_wav(self.activity(data), montage, out)
            self.assertEqual(out.read_bytes(), b"preserve")
        src = self.activity(np.zeros((1,28)))
        with src.open("ab") as handle: handle.write(b"extra")
        with self.assertRaises(ValueError): render_wav(src, montage, out)
        src = self.activity(np.zeros((1,28)))
        for kwargs in ({"carrier_hz":22050}, {"spread_cents":51}, {"peak_fraction":0},
                       {"sample_rate_hz":8000}, {"sample_rate_hz":44100.0}):
            with self.assertRaises(ValueError): render_wav(src, montage, out, **kwargs)
        self.assertFalse(list(self.root.glob(".scalp-audio-*")))

    def test_missing_duplicate_nonfinite_and_wrong_count_montages_rejected(self):
        self.montage()
        path=self.root / "montage.csv"
        text=path.read_text()
        for invalid in (text.replace("Cz,0", "E01,0"), text.replace("Cz,0", "Cz,nan"),
                        "\n".join(text.splitlines()[:-1])+"\n"):
            path.write_text(invalid)
            with self.assertRaises(ValueError): load_montage(path, "Cz")
        path.write_text(text)
        with self.assertRaises(ValueError): load_montage(path, "missing")


if __name__ == "__main__":
    unittest.main()
