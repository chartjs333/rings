"""End-to-end compatibility of MIDI rendering, PCM and the spatial replay."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
# Above the core's tiling cutoff; sparse distant rows make a node permutation observable.
NODES = 2049
STIMULUS = 205
ID_BASE = (1 << 63) + 10_000
ROWS = {
    1: [(STIMULUS, .95)],
    STIMULUS: [(1, -.11), (STIMULUS, .10)],
    757: [(STIMULUS, .3125)],
    1474: [(1, -.13), (STIMULUS, .61), (1474, .12)],
    2048: [(1, .77), (1474, .44)],
}
THRESHOLD = .125
TAIL = 8
DURATION = 86 + TAIL
PITCHES = list(range(40, 69))


def run(args):
    result = subprocess.run(list(map(str, args)), capture_output=True, text=True)
    if result.returncode:
        raise AssertionError(f"{args[0]} exited with {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result


def write_graph(graph, coords, nodes, unsorted=False):
    offsets, pre, weight = [0], [], []
    for node in range(nodes):
        edges = ROWS.get(node, ())
        # Swapping the two stimulus inputs selects the CSR fallback. This two-term
        # sum is exactly commutative, so the expected tracks and journal are identical.
        for source, value in (reversed(edges) if unsorted and node == STIMULUS else edges):
            pre.append(source)
            weight.append(value)
        offsets.append(len(pre))
    with graph.open("wb") as f:
        f.write(struct.pack("<8sQQ", b"RINGSCSR", nodes, len(pre)))
        for values, dtype in ((range(ID_BASE, ID_BASE + nodes), "<u8"), (offsets, "<i8"),
                              (pre, "<i4"), (weight, "<f8")):
            f.write(np.fromiter(values, dtype).tobytes())
    with coords.open("w", encoding="ascii") as f:
        f.write("root_id,x_um,y_um,z_um\n")
        for i in reversed(range(nodes)):
            f.write(f"{ID_BASE + i},{i},{i % 11},{i % 17}\n")


def write_score(path):
    # Format-0 SMF, 500 ticks per quarter, default 500000 microseconds per quarter.
    # One tick is one millisecond. Include a pedal-held note and a velocity-zero note-off.
    messages, intervals = [], {}
    for pitch in PITCHES[:-1]:
        start = 2 + pitch % 4
        end = 80 if pitch == 45 else 12 + pitch % 5
        messages += [(start, 0x90, pitch, 40 + pitch), (end, 0x80, pitch, 0)]
        intervals[pitch] = [(start, end)]
    messages += [(3, 0xB1, 64, 127), (4, 0x91, 68, 90), (5, 0x91, 68, 0),
                 (16, 0xB1, 64, 0), (78, 0x90, 68, 42), (86, 0x80, 68, 0),
                 (81, 0x90, 40, 30), (85, 0x90, 40, 0)]
    intervals[68] = [(4, 16), (78, 86)]
    intervals[40].append((81, 85))
    track, previous = bytearray(), 0
    for tick, status, key, value in sorted(messages, key=lambda m: m[0]):
        track.extend((tick - previous, status, key, value))
        previous = tick
    track.extend(b"\x00\xff\x2f\x00")
    path.write_bytes(struct.pack(">4sIHHH4sI", b"MThd", 6, 0, 1, 500, b"MTrk", len(track)) + track)
    return intervals


def reference(intervals):
    # Independent float64 scalar CSR recurrence for the five connected cells.
    # Every other cell is isolated, receives no drive and produces exactly zero.
    state = {n: [0.] * len(PITCHES) for n in ROWS}
    phase = {n: [0.] * len(PITCHES) for n in ROWS}
    frames = [state]
    tau = 2 * math.pi
    for tick in range(DURATION):
        nxt = {}
        for n, edges in ROWS.items():
            nxt[n] = []
            for j, pitch in enumerate(PITCHES):
                drive = n == STIMULUS and any(a <= tick < b for a, b in intervals[pitch])
                total = 0.
                for source, weight in edges:
                    total += weight * state[source][j]
                u = float(drive) + .4 * total
                raw = phase[n][j] + (tau * 10 * .001) + u * .001
                angle = raw - tau * math.floor((raw + math.pi) * (1. / tau))
                if angle < -math.pi:
                    angle += tau
                if angle >= math.pi:
                    angle -= tau
                phase[n][j] = angle
                nxt[n].append(u if abs(angle) <= math.pi / 2 and u > 0 else 0.)
        state = nxt
        frames.append(state)
    return frames


def expected_journal(frames, first, stop):
    result = bytearray(struct.pack("<8sIIId", b"EEG2AM01", NODES, 28, DURATION, THRESHOLD))
    for t in range(1, len(frames)):
        entries = []
        for n in sorted(ROWS):
            for j in range(first, stop):
                prev, curr = frames[t - 1][n][j], frames[t][n][j]
                if prev != curr and max(curr, prev) > THRESHOLD:
                    entries.append(struct.pack("<Qd", n * 28 + j - first, curr))
        if entries:
            result.extend(struct.pack("<IQ", t, len(entries)))
            result.extend(b"".join(entries))
    return bytes(result)


class JavaMidiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.tmp = Path(cls.scratch.name)
        cls.graph = cls.tmp / "graph.bin"
        cls.coords = cls.tmp / "coordinates.csv"
        cls.midi = cls.tmp / "chord.mid"
        write_graph(cls.graph, cls.coords, NODES)
        cls.frames = reference(write_score(cls.midi))
        cls.out = cls.tmp / "cpu"
        cls.args = [sys.executable, ROOT / "midi2/run.py", "--graph", cls.graph,
                    "--coordinates", cls.coords, "--midi", cls.midi, "--stimulus", ID_BASE + STIMULUS,
                    "--tail-ms", TAIL, "--threshold", THRESHOLD, "--spread-cents", 37]
        run([*cls.args, "--backend", "java", "--threads", 3, "--out", cls.out])

    def test_pcm_matches_dense_chaconne(self):
        classes = self.tmp / "reference-classes"
        classes.mkdir()
        compiler = ["javac"] if shutil.which("javac") else ["java", "-m", "jdk.compiler/com.sun.tools.javac.Main"]
        run([*compiler, "-encoding", "UTF-8", "-d", classes, *sorted((ROOT / "java").glob("*.java"))])
        wav = self.tmp / "dense.wav"
        run(["java", "-Drings.chaconne.engine=dense", "-XX:-UseFMA", "-cp", classes, "Chaconne",
             "--graph", self.graph, "--coords", self.coords, "--midi", self.midi, "--output", wav,
             "--stimulus", ID_BASE + STIMULUS, "--threads", 1, "--tail-ms", TAIL,
             "--threshold", THRESHOLD, "--spread-cents", 37])
        self.assertTrue((self.out / "music.wav").read_bytes() == wav.read_bytes(), "PCM differs")
        with wave.open(str(wav), "rb") as f:
            self.assertEqual((f.getframerate(), f.getsampwidth(), f.getnchannels()), (44100, 2, 1))
            self.assertEqual(f.getnframes(), math.ceil((DURATION + 1) * 44100 / 1000))
            self.assertTrue(any(f.readframes(f.getnframes())))

    def test_all_amplitudes_and_metadata(self):
        folders = sorted(self.out.glob("voices-*"))
        self.assertEqual([p.name for p in folders], ["voices-01", "voices-02"])
        for folder, first in zip(folders, (0, 28)):
            pitches = PITCHES[first:first + 28]
            meta = json.loads((folder / "run.json").read_text("utf-8"))
            self.assertEqual(meta["pitches"], pitches)
            self.assertEqual(meta["channel_names"], [f"MIDI {p}" for p in pitches] + ["—"] * (28-len(pitches)))
            self.assertEqual((meta["samples"], meta["threshold"], meta["midi"]), (DURATION, THRESHOLD, self.midi.name))
            self.assertEqual(meta["graph_sha256"], hashlib.sha256(self.graph.read_bytes()).hexdigest())
            self.assertTrue((folder / "amplitudes.bin").read_bytes() ==
                            expected_journal(self.frames, first, first + len(pitches)), folder.name)

    def test_unsorted_graph_uses_original_cell_order(self):
        graph = self.tmp / "unsorted.bin"
        write_graph(graph, self.tmp / "unsorted.csv", NODES, unsorted=True)
        args = self.args.copy()
        args[args.index("--graph") + 1] = graph
        dest = self.tmp / "csr"
        run([*args, "--backend", "java", "--threads", 2, "--out", dest])
        for file in ("music.wav", "voices-01/amplitudes.bin", "voices-02/amplitudes.bin"):
            self.assertTrue((self.out / file).read_bytes() == (dest / file).read_bytes(), file)

    def test_render_and_batch_timings(self):
        timing = json.loads((self.out / "timing.json").read_text("utf-8"))
        self.assertEqual(timing["backend"], "java-cpu")
        self.assertEqual((timing["duration_ms"], timing["voice_batches"], timing["threads"]),
                         (DURATION, 2, 3))
        self.assertEqual([b["pitches"] for b in timing["batches"]], [PITCHES[:28], PITCHES[28:]])
        simulation = sum(b["simulation_seconds"] for b in timing["batches"])
        self.assertAlmostEqual(simulation, timing["simulation_seconds"], places=7)
        self.assertGreater(timing["render_seconds"], simulation)

    def test_player_replays_values_and_original_coordinates_after_seek(self):
        spec = importlib.util.spec_from_file_location("midi_player", ROOT / "midi2/play.py")
        player = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(player)
        replay = player.Replay(self.out, self.graph, self.coords)
        self.assertEqual(replay.info["channels"][1:], [f"MIDI {p}" for p in PITCHES])
        # Check all-pitch maxima, the separate last pitch, the decay tail and a backwards seek.
        for channel, step in [(0, 0), (0, 7), (29, 12), (1, 12), (0, 86), (29, 88), (0, DURATION), (29, 6)]:
            data = np.frombuffer(replay.frame(channel, step), "<f4").reshape(-1, 4)
            actual = {tuple(row[:3]): row[3] for row in data}
            want = {}
            for n, amps in self.frames[step].items():
                amplitude = max(amps) if channel == 0 else amps[channel - 1]
                if amplitude > THRESHOLD:
                    xyz = ((np.array([n, n % 11, n % 17]) - [1024, 5, 8]) / 1024).astype("<f4")
                    want[tuple(xyz)] = np.float32(amplitude)
            self.assertEqual(actual, want, (channel, step))

    def test_all_rest_excerpt(self):
        target = self.tmp / "silence"
        run([*self.args, "--backend", "java", "--threads", 1, "--duration-ms", 1, "--out", target])
        self.assertEqual((target / "voices-01/amplitudes.bin").read_bytes(),
                         struct.pack("<8sIIId", b"EEG2AM01", NODES, 28, 1, THRESHOLD))
        with wave.open(str(target / "music.wav"), "rb") as f:
            self.assertEqual(f.getnframes(), 89)
            self.assertFalse(any(f.readframes(89)))

    def test_gpu_equivalence_when_available(self):
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("CuPy unavailable")
        try:
            devices = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as e:
            self.skipTest(f"CUDA unavailable: {e}")
        if devices == 0:
            self.skipTest("No CUDA device")
        target = self.tmp / "gpu"
        run([*self.args, "--backend", "gpu", "--out", target])
        for file in ("music.wav", "voices-01/amplitudes.bin", "voices-02/amplitudes.bin"):
            self.assertTrue((target / file).read_bytes() == (self.out / file).read_bytes(), file)


if __name__ == "__main__":
    unittest.main()
