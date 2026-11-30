"""Targeted exactness tests for MIDI CPU optimizations: dense tiled engine, silence jumps,
trailing early exit, duplicate-voice coalescing, >28-pitch second batch, upper-bound fallback,
zero threshold, and pure Java 21 scalar mode."""
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ID_BASE = (1 << 63) + 50_000


def run(args):
    result = subprocess.run(list(map(str, args)), capture_output=True, text=True)
    if result.returncode:
        raise AssertionError(f"{args[0]} exited with {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result


def build_dense_test_graph(nodes=2112, stimulus=137, exploding=False):
    """Deterministic strictly-sorted CSR graph with >2048 nodes where activity rapidly fans out
    to >500 nodes, exercising the tiled AVX2 push kernel, hot-source projection, slot compaction,
    and stride shrinking. When exploding=True, weights violate ||0.4 W+||_inf < 1 so the
    upper-bound candidate proof must fall back cleanly to full observation."""
    rng = np.random.default_rng(202604)
    offsets = [0]
    pre = []
    weight = []
    # Guarantee strong fan-out from stimulus through rings + random feedback edges
    for dst in range(nodes):
        srcs = set()
        if dst < 600:
            srcs.add((dst - 1) % 600)
            srcs.add((dst - 7) % 600)
            if dst % 3 == 0:
                srcs.add(stimulus)
        for _ in range(4):
            srcs.add(int(rng.integers(0, nodes)))
        sorted_srcs = sorted(srcs)
        raw_w = []
        for s in sorted_srcs:
            # Mix positive and negative rational weights (repeated values exercise localDict)
            val = ((s * 17 + dst * 31) % 7) - 2
            if val == 0:
                val = 1
            raw_w.append(float(val))
        denom = max(1.0, sum(abs(v) for v in raw_w))
        scale = 6.0 if exploding else 1.0
        for s, v in zip(sorted_srcs, raw_w):
            pre.append(s)
            weight.append((v / denom) * scale)
        offsets.append(len(pre))
    return offsets, pre, weight


def write_graph(graph_path, coords_path, nodes, offsets, pre, weight):
    with graph_path.open("wb") as f:
        f.write(struct.pack("<8sQQ", b"RINGSCSR", nodes, len(pre)))
        np.arange(ID_BASE, ID_BASE + nodes, dtype="<u8").tofile(f)
        np.array(offsets, dtype="<i8").tofile(f)
        np.array(pre, dtype="<i4").tofile(f)
        np.array(weight, dtype="<f8").tofile(f)
    with coords_path.open("w", encoding="ascii") as f:
        f.write("root_id,x_um,y_um,z_um\n")
        for i in range(nodes):
            f.write(f"{ID_BASE + i},{i % 73},{(i * 3) % 59},{(i * 7) % 41}\n")


def write_midi_intervals(midi_path, intervals_by_pitch):
    # Format-0 SMF, 500 ticks/quarter at 500000 us/quarter => 1 tick = 1 ms.
    events = []
    for pitch, ivs in intervals_by_pitch.items():
        for a, b in ivs:
            events.append((a, 0x90, pitch, 80))
            events.append((b, 0x80, pitch, 0))
    events.sort(key=lambda e: (e[0], 0 if e[1] == 0x80 else 1, e[2]))
    track = bytearray()
    prev = 0
    for tick, status, key, vel in events:
        delta = tick - prev
        prev = tick
        # Variable-length quantity encoding
        vlq = [delta & 0x7F]
        delta >>= 7
        while delta:
            vlq.append((delta & 0x7F) | 0x80)
            delta >>= 7
        track.extend(reversed(vlq))
        track.extend((status, key, vel))
    track.extend(b"\x00\xff\x2f\x00")
    midi_path.write_bytes(struct.pack(">4sIHHH4sI", b"MThd", 6, 0, 1, 500, b"MTrk", len(track)) + track)


def reference_sim_batch(nodes, offsets, pre, weight, stimulus, duration, threshold, intervals_list):
    """Independent dense float64 scalar reference (exact CSR order, no FMA assumptions)."""
    k = len(intervals_list)
    state = np.zeros((nodes, k), dtype=np.float64)
    phase = np.zeros((nodes, k), dtype=np.float64)
    tau = 2.0 * math.pi
    omega_dt = tau * 10.0 * 0.001
    inv_tau = 1.0 / tau
    half_pi = math.pi / 2.0

    # Precompute dense CSR rows as Python lists for exact sequential sum
    rows = [(pre[offsets[i]:offsets[i + 1]], weight[offsets[i]:offsets[i + 1]]) for i in range(nodes)]
    keys = np.zeros((duration, k), dtype=np.float64)
    for c, ivs in enumerate(intervals_list):
        for a, b in ivs:
            keys[a:min(b, duration), c] = 1.0

    journal = bytearray(struct.pack("<8sIIId", b"EEG2AM01", nodes, 28, duration, threshold))
    for t in range(duration):
        nxt = np.zeros_like(state)
        entries = []
        for i in range(nodes):
            ps, ws = rows[i]
            ext = keys[t] if i == stimulus else None
            for c in range(k):
                s = 0.0
                for p, w in zip(ps, ws):
                    s += w * state[p, c]
                u = (float(ext[c]) if ext is not None else 0.0) + 0.4 * s
                raw = phase[i, c] + omega_dt + u * 0.001
                if abs(raw) <= 1048576.0:
                    ang = raw - tau * math.floor((raw + math.pi) * inv_tau)
                else:
                    ang = math.remainder(raw, tau)
                if ang < -math.pi:
                    ang += tau
                if ang >= math.pi:
                    ang -= tau
                phase[i, c] = ang
                v = u if (abs(ang) <= half_pi and u > 0.0) else 0.0
                nxt[i, c] = v
                old = state[i, c]
                if v != old and (v > threshold or old > threshold):
                    entries.append(struct.pack("<Qd", i * 28 + c, v))
        if entries:
            journal.extend(struct.pack("<IQ", t + 1, len(entries)))
            journal.extend(b"".join(entries))
        state = nxt
    return bytes(journal)


class MidiOptimizationExactnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.tmp = Path(cls.scratch.name)
        cls.nodes = 2112
        cls.stimulus = 137
        cls.offsets, cls.pre, cls.weight = build_dense_test_graph(cls.nodes, cls.stimulus, exploding=False)
        cls.graph = cls.tmp / "dense_graph.bin"
        cls.coords = cls.tmp / "dense_coords.csv"
        write_graph(cls.graph, cls.coords, cls.nodes, cls.offsets, cls.pre, cls.weight)

        # Compile legacy RingsCpu + Chaconne dense reference once for exact cross-checks
        cls.ref_classes = cls.tmp / "ref_classes"
        cls.ref_classes.mkdir()
        compiler = ["javac"] if shutil.which("javac") else ["java", "-m", "jdk.compiler/com.sun.tools.javac.Main"]
        run([*compiler, "-encoding", "UTF-8", "-d", cls.ref_classes, *sorted((ROOT / "java").glob("*.java"))])

    def test_dense_tiled_multi_batch_silence_duplicates_and_scalar_fallback(self):
        # 33 pitches => 2 batches (28 + 5):
        # - Batch 1 has duplicate chords, staggered starts, mid-piece silence jumps, and early endings
        #   so slot compaction and stride shrinking (32 -> 16 -> 8 -> 4 -> 2 -> 1) are all exercised!
        # - Batch 2 has long leading silence (starts at 110ms) and trailing silence (ends at 135ms, dur=240ms)
        #   with duplicate voices and decay transitions across the 10Hz gate.
        duration = 240
        threshold = 0.02
        intervals = {}
        # Batch 1: pitches 40..67 (28 pitches)
        intervals[40] = [(0, 40), (150, 185)]      # mid-piece silence jump [40..150)
        intervals[41] = [(0, 40), (150, 185)]      # exact duplicate of 40
        intervals[42] = [(0, 95)]                  # long continuous note across closed gate
        intervals[43] = [(12, 35)]                 # short note -> finishes early (slot removal!)
        intervals[44] = [(12, 35)]                 # exact duplicate of 43
        for idx, p in enumerate(range(45, 68)):
            start = (idx * 7) % 120
            stop = min(duration - 20, start + 18 + (idx % 11))
            intervals[p] = [(start, stop)]
        # Batch 2: pitches 70..74 (5 pitches), long leading silence + trailing silence
        intervals[70] = [(110, 132)]
        intervals[71] = [(110, 132)]               # duplicate in batch 2
        intervals[72] = [(115, 135)]
        intervals[73] = [(120, 130)]
        intervals[74] = [(180, 195)]               # late isolated note after silence

        midi = self.tmp / "multi_batch.mid"
        write_midi_intervals(midi, intervals)

        out_vec = self.tmp / "out_vec"
        run([sys.executable, ROOT / "midi2/run.py", "--backend", "java", "--threads", "4",
             "--graph", self.graph, "--coordinates", self.coords, "--midi", midi,
             "--stimulus", str(ID_BASE + self.stimulus), "--duration-ms", str(duration),
             "--tail-ms", "50", "--threshold", str(threshold), "--spread-cents", "37",
             "--out", out_vec])

        # 1. Exact PCM check vs dense Chaconne reference
        ref_wav = self.tmp / "ref_multi.wav"
        run(["java", "-Drings.chaconne.engine=dense", "-XX:-UseFMA", "-cp", self.ref_classes, "Chaconne",
             "--graph", self.graph, "--coords", self.coords, "--midi", midi, "--output", ref_wav,
             "--stimulus", str(ID_BASE + self.stimulus), "--threads", "1",
             "--duration-ms", str(duration), "--tail-ms", "50",
             "--threshold", str(threshold), "--spread-cents", "37"])
        self.assertEqual((out_vec / "music.wav").read_bytes(), ref_wav.read_bytes(),
                         "Dense multi-batch music.wav differs from reference")

        # 2. Exact amplitudes.bin check for Batch 2 (long leading & trailing silence + duplicates)
        b2_pitches = sorted(p for p in intervals if p >= 70)
        expected_b2 = reference_sim_batch(
            self.nodes, self.offsets, self.pre, self.weight, self.stimulus,
            duration, threshold, [intervals[p] for p in b2_pitches])
        self.assertEqual((out_vec / "voices-02/amplitudes.bin").read_bytes(), expected_b2,
                         "Batch 2 amplitudes.bin differs from exact scalar reference")

        # 3. Verify pure Java 21 scalar compilation & execution matches vector-256 byte-for-byte
        scalar_cls = self.tmp / "scalar_cls"
        scalar_cls.mkdir()
        compiler = ["javac", "--release", "21"] if shutil.which("javac") else [
            "java", "-m", "jdk.compiler/com.sun.tools.javac.Main", "-source", "21", "-target", "21"]
        run([*compiler, "-encoding", "UTF-8", "-d", scalar_cls,
             ROOT / "java/ChaconneScore.java", ROOT / "java/ChaconneAudio.java", ROOT / "midi2/MidiCpu.java"])
        scalar_tracks = self.tmp / "scalar_tracks"
        scalar_stage = self.tmp / "scalar_stage"
        scalar_tracks.mkdir()
        scalar_stage.mkdir()
        meta1 = json.loads((out_vec / "voices-01/run.json").read_text("utf-8"))
        run(["java", "-Xmx2g", "-XX:-UseFMA", "-cp", scalar_cls, "MidiCpu",
             self.graph, self.coords, midi, str(duration), "50", str(ID_BASE + self.stimulus),
             str(threshold), "37", "4", meta1["graph_sha256"], scalar_tracks, scalar_stage])
        for rel in ("music.wav", "voices-01/amplitudes.bin", "voices-02/amplitudes.bin"):
            self.assertEqual((out_vec / rel).read_bytes(), (scalar_stage / rel).read_bytes(),
                             f"Scalar Java 21 differs from vector-256 on {rel}")
        sc_timing = json.loads((scalar_stage / "cpu-timing.json").read_text("utf-8"))
        self.assertEqual(sc_timing["simd_kernel"], "scalar")

    def test_unnormalized_graph_and_zero_threshold_fallbacks(self):
        # Build an unnormalized graph where ||0.4 W+||_inf > 1 so upper-bound proof F(U)<=U MUST fail
        # and cleanly fall back to exact full-frame observation.
        nodes = 2112
        stimulus = 137
        offsets, pre, weight = build_dense_test_graph(nodes, stimulus, exploding=True)
        g_path = self.tmp / "exploding.bin"
        c_path = self.tmp / "exploding.csv"
        write_graph(g_path, c_path, nodes, offsets, pre, weight)

        intervals = {60: [(3, 18), (45, 55)], 64: [(3, 18), (45, 55)], 67: [(10, 28)]}
        midi = self.tmp / "fallback.mid"
        write_midi_intervals(midi, intervals)
        duration = 65

        for label, thresh in (("exploding", 0.5), ("zero_thresh", 0.0)):
            with self.subTest(case=label):
                use_g = g_path if label == "exploding" else self.graph
                use_c = c_path if label == "exploding" else self.coords
                use_off, use_pre, use_w = (offsets, pre, weight) if label == "exploding" else (
                    self.offsets, self.pre, self.weight)
                dest = self.tmp / f"out_{label}"
                run([sys.executable, ROOT / "midi2/run.py", "--backend", "java", "--threads", "4",
                     "--graph", use_g, "--coordinates", use_c, "--midi", midi,
                     "--stimulus", str(ID_BASE + stimulus), "--duration-ms", str(duration),
                     "--tail-ms", "10", "--threshold", str(thresh), "--spread-cents", "25",
                     "--out", dest])
                expected = reference_sim_batch(
                    nodes, use_off, use_pre, use_w, stimulus, duration, thresh,
                    [intervals[p] for p in sorted(intervals)])
                self.assertEqual((dest / "voices-01/amplitudes.bin").read_bytes(), expected,
                                 f"{label} amplitudes.bin mismatch")


if __name__ == "__main__":
    unittest.main()
