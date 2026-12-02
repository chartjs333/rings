"""Checkpoint protocol tests use synthetic states only; no patient fixtures."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from eeg_integer import checkpoint as cp


def identity(label="synthetic-test"):
    return cp.Identity(label, "1" * 64, "2" * 64, "3" * 64)


def base_state():
    return cp.PatientSnapshot(identity(), 0, np.zeros(3, dtype=np.int64), {
        "amplitude": np.zeros((3, 32), dtype=np.int32),
        "phase": np.zeros((3, 32), dtype=np.int32),
        "episodes": np.zeros(3, dtype=np.int32),
    })


def child(base, change=1):
    fields = {name: value.copy() for name, value in base.fields.items()}
    fields["amplitude"][0, 0] += change
    fields["episodes"][0] += 1
    return cp.PatientSnapshot(base.identity, base.revision + 1,
                              base.channel_tick + 1, fields, cp.snapshot_hash(base))


def shards(base, target):
    return [cp.make_delta(base, target, [channel], worker_id=f"worker-{channel}")
            for channel in range(base.channel_count)]


class DeltaTests(unittest.TestCase):
    def test_exact_int32_extremes_sparse_dense_and_order_independence(self):
        base = base_state()
        base.fields["amplitude"][0, 7] = np.iinfo(np.int32).min
        target = child(base)
        target.fields["amplitude"][0, 7] = np.iinfo(np.int32).max
        target.fields["phase"][1, :] = np.arange(32, dtype=np.int32)
        target.fields["amplitude"][2, 4] = np.iinfo(np.int32).min
        old_hash = cp.snapshot_hash(base)
        patches = shards(base, target)
        modes = {change.mode for patch in patches for change in patch.changes}
        self.assertEqual(modes, {"add", "replace"})
        result = cp.reduce_deltas(base, reversed(patches))
        self.assertEqual(cp.snapshot_hash(result), cp.snapshot_hash(target))
        self.assertEqual(cp.snapshot_hash(base), old_hash)
        self.assertEqual(int(result.fields["episodes"][0]), 1)
        self.assertEqual(int(result.fields["amplitude"][0, 7]), 2147483647)

    def test_default_requires_complete_disjoint_coverage_and_unique_workers(self):
        base = base_state()
        target = child(base)
        patches = shards(base, target)
        for invalid in (patches[:2], patches + [patches[0]], [patches[0], patches[0], patches[2]]):
            with self.subTest(invalid=len(invalid)), self.assertRaises(cp.CheckpointError):
                cp.reduce_deltas(base, invalid)
        duplicate_worker = cp.make_delta(base, target, [1], worker_id="worker-0")
        with self.assertRaisesRegex(cp.CheckpointError, "duplicate worker"):
            cp.reduce_deltas(base, [patches[0], duplicate_worker, patches[2]])
        result = cp.reduce_deltas(base, [patches[0]], expected_channels=[0])
        np.testing.assert_array_equal(result.channel_tick, [1, 0, 0])
        np.testing.assert_array_equal(result.fields["amplitude"][1:], base.fields["amplitude"][1:])

    def test_stale_cross_identity_and_backwards_time_are_rejected(self):
        base = base_state()
        target = child(base)
        with self.assertRaises(cp.StaleCheckpointError):
            cp.reduce_deltas(target, shards(base, target))
        other = cp.PatientSnapshot(identity("synthetic-other"), target.revision,
                                    target.channel_tick, target.fields, target.parent_hash)
        with self.assertRaises(cp.IdentityMismatchError):
            cp.make_delta(base, other)
        backwards = child(target)
        backwards.channel_tick[1] = 0
        with self.assertRaises(cp.StaleCheckpointError):
            cp.make_delta(target, backwards)

    def test_checksum_and_addition_bounds_are_verified_before_arithmetic(self):
        base = base_state()
        target = child(base)
        patch = cp.make_delta(base, target)
        first = patch.changes[0]
        self.assertEqual(first.mode, "add")
        damaged_values = first.values.copy()
        damaged_values[0] += 1
        damaged = replace(patch, changes=(replace(first, values=damaged_values),) + patch.changes[1:])
        with self.assertRaisesRegex(cp.CheckpointError, "checksum"):
            cp.reduce_deltas(base, [damaged])
        # Valid checksum is not enough: a peer may send a well-formed but
        # arithmetically impossible addition. Test both int64 overflow directions.
        for impossible in (np.iinfo(np.int64).max, np.iinfo(np.int64).min):
            values = first.values.copy()
            values[0] = impossible
            forged = replace(patch, changes=(replace(first, values=values),) + patch.changes[1:])
            forged = replace(forged, checksum=cp._patch_hash(forged))
            with self.subTest(impossible=int(impossible)), self.assertRaisesRegex(cp.CheckpointError, "overflow"):
                cp.reduce_deltas(base, [forged])

    def test_float_or_wrong_width_state_cannot_enter_protocol(self):
        for dtype in (np.float32, np.float64, np.int64, np.uint32):
            with self.subTest(dtype=dtype), self.assertRaises(cp.CheckpointError):
                cp.PatientSnapshot(identity(), 0, np.zeros(1, dtype=np.int64),
                                   {"phase": np.zeros((1, 3), dtype=dtype)})


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "checkpoints"
        self.store = cp.PatientCheckpointStore(self.root, identity())

    def tearDown(self):
        self.temporary.cleanup()

    def test_roundtrip_atomic_reduce_apply_replay_and_two_self_contained_generations(self):
        base = base_state()
        self.assertIsNone(self.store.load_latest())
        self.store.save(base)
        target = child(base)
        patches = shards(base, target)
        committed = self.store.commit_patches(base, patches)
        self.assertEqual(cp.snapshot_hash(committed), cp.snapshot_hash(target))
        replay = self.store.commit_patches(base, reversed(patches))
        self.assertEqual(cp.snapshot_hash(replay), cp.snapshot_hash(target))
        final = child(target)
        self.store.commit_patches(target, shards(target, final))
        paths = sorted(self.root.glob("gen-*"))
        self.assertEqual(len(paths), 2)
        self.assertEqual(cp.snapshot_hash(self.store.load_latest()), cp.snapshot_hash(final))
        # Delete the older directory: the newer generation has no dependency on
        # manifests, delta files, or directory entries in that older generation.
        import shutil
        shutil.rmtree(paths[0])
        self.assertEqual(cp.snapshot_hash(self.store.load_latest()), cp.snapshot_hash(final))
        with self.assertRaises(cp.StaleCheckpointError):
            self.store.commit_patches(base, patches)

    def test_hash_identity_and_parent_cas_prevent_wrong_run_restore_or_save(self):
        base = base_state()
        self.store.save(base)
        target = child(base)
        wrong_parent = replace(target, parent_hash="a" * 64)
        with self.assertRaises(cp.StaleCheckpointError):
            self.store.save(wrong_parent)
        with self.assertRaises(cp.IdentityMismatchError):
            self.store.load_latest(identity("synthetic-other"))
        wrong_identity = replace(target, identity=identity("synthetic-other"))
        with self.assertRaises(cp.IdentityMismatchError):
            self.store.save(wrong_identity)
        self.assertEqual(cp.snapshot_hash(self.store.load_latest()), cp.snapshot_hash(base))

    def test_partial_or_corrupt_latest_falls_back_with_diagnostic(self):
        base = base_state()
        self.store.save(base)
        target = child(base)
        latest = self.store.save(target)
        orphan = self.root / ".tmp-generation-crashed-writer"
        orphan.mkdir()
        (orphan / "manifest.json").write_text("partial")
        (latest / "manifest.json").write_bytes(b"corrupt")
        restored = self.store.load_latest()
        self.assertEqual(cp.snapshot_hash(restored), cp.snapshot_hash(base))
        self.assertTrue(self.store.last_recovery_errors)
        self.assertFalse(orphan.exists())
        # Recovery permits repairing exactly that damaged next generation.
        self.store.save(target)
        self.assertEqual(cp.snapshot_hash(self.store.load_latest()), cp.snapshot_hash(target))

    def test_corrupt_changed_payload_falls_back_but_total_loss_is_not_silent(self):
        base = base_state()
        previous = self.store.save(base)
        target = child(base)
        latest = self.store.save(target)
        manifest = json.loads((latest / "manifest.json").read_text())
        changed = latest / manifest["blocks"][0]["name"]
        content = bytearray(changed.read_bytes())
        content[-1] ^= 1
        changed.write_bytes(content)
        self.assertEqual(cp.snapshot_hash(self.store.load_latest()), cp.snapshot_hash(base))
        (previous / "manifest.sha256").write_text("0" * 64 + "\n")
        with self.assertRaisesRegex(cp.CheckpointError, "no valid checkpoint"):
            self.store.load_latest()

    def test_unchanged_channel_blocks_reused_even_when_tick_advances(self):
        base = base_state()
        previous = self.store.save(base)
        target = child(base)
        latest = self.store.save(target)
        before = json.loads((previous / "manifest.json").read_text())
        after = json.loads((latest / "manifest.json").read_text())
        self.assertEqual(before["blocks"][1]["sha256"], after["blocks"][1]["sha256"])
        left = previous / before["blocks"][1]["name"]
        right = latest / after["blocks"][1]["name"]
        if left.stat().st_nlink > 1:
            self.assertEqual(left.stat().st_ino, right.stat().st_ino)
        self.assertEqual(left.read_bytes(), right.read_bytes())
        self.assertNotEqual(before["blocks"][0]["sha256"], after["blocks"][0]["sha256"])

    def test_disk_failure_before_commit_preserves_previous_and_removes_partial(self):
        base = base_state()
        self.store.save(base)
        target = child(base)
        original = cp._write_bytes

        def fail_manifest(path, content):
            if path.name == "manifest.json":
                raise OSError("synthetic disk full")
            return original(path, content)

        with mock.patch.object(cp, "_write_bytes", side_effect=fail_manifest):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.store.save(target)
        self.assertEqual(cp.snapshot_hash(self.store.load_latest()), cp.snapshot_hash(base))
        self.assertEqual(list(self.root.glob(".tmp-generation-*")), [])
        self.store.save(target)
        self.assertEqual(cp.snapshot_hash(self.store.load_latest()), cp.snapshot_hash(target))

    def test_unsupported_hardlinks_fall_back_to_independent_block_files(self):
        base = base_state()
        self.store.save(base)
        target = child(base)
        with mock.patch.object(cp.os, "link", side_effect=OSError("synthetic unsupported filesystem")):
            self.store.save(target)
        self.assertEqual(cp.snapshot_hash(self.store.load_latest()), cp.snapshot_hash(target))

    def test_crash_after_directory_commit_recovers_without_current_pointer(self):
        base = base_state()
        self.store.save(base)
        target = child(base)
        self.store.save(target)
        final = child(target)
        original = cp._write_bytes

        def fail_pointer(path, content):
            if path.name.startswith(".tmp-current-"):
                raise OSError("synthetic crash after commit")
            return original(path, content)

        with mock.patch.object(cp, "_write_bytes", side_effect=fail_pointer):
            with self.assertRaisesRegex(OSError, "after commit"):
                self.store.save(final)
        recovered = cp.PatientCheckpointStore(self.root, identity())
        self.assertEqual(cp.snapshot_hash(recovered.load_latest()), cp.snapshot_hash(final))
        self.assertEqual(len(list(self.root.glob("gen-*"))), 2)
        recovered.save(final)  # Idempotent retry after an uncertain I/O result.
        self.assertEqual(len(list(self.root.glob("gen-*"))), 2)


class AsyncTests(unittest.TestCase):
    def test_bounded_queue_preserves_lineage_and_owns_captured_arrays(self):
        started = threading.Event()
        release = threading.Event()
        captured = []

        class SlowStore:
            def save(self, snapshot):
                started.set()
                if not release.wait(5):
                    raise TimeoutError("synthetic writer was not released")
                captured.append(cp.snapshot_hash(snapshot))

        base = base_state()
        target = child(base)
        final = child(target)
        original_hash = cp.snapshot_hash(base)
        writer = cp.AsyncCheckpointWriter(SlowStore())
        try:
            self.assertTrue(writer.submit(base))
            self.assertTrue(started.wait(2))
            base.fields["amplitude"][0, 4] = 123
            self.assertTrue(writer.submit(target))
            started_at = time.monotonic()
            self.assertFalse(writer.submit(final))
            self.assertLess(time.monotonic() - started_at, 0.5)
            with self.assertRaises(TimeoutError):
                writer.flush(timeout=0.01)
            release.set()
            writer.flush(timeout=2)
            self.assertTrue(writer.submit(final))
            writer.flush(timeout=2)
            self.assertEqual(captured, [original_hash, cp.snapshot_hash(target), cp.snapshot_hash(final)])
            self.assertFalse(writer.busy)
        finally:
            release.set()
            writer.close(timeout=2)

    def test_disk_failure_is_reported_from_async_interface(self):
        class BrokenStore:
            def save(self, snapshot):
                raise OSError("synthetic disk failure")

        writer = cp.AsyncCheckpointWriter(BrokenStore())
        writer.submit(base_state())
        with self.assertRaisesRegex(cp.CheckpointError, "asynchronous") as error:
            writer.flush(timeout=2)
        self.assertIsInstance(error.exception.__cause__, OSError)
        with self.assertRaises(cp.CheckpointError):
            writer.submit(base_state())
        with self.assertRaises(cp.CheckpointError):
            writer.close(timeout=2)

    def test_async_cannot_drop_parent_revision(self):
        class MemoryStore:
            def save(self, snapshot):
                pass

        base = base_state()
        missing_parent = child(child(base))
        with cp.AsyncCheckpointWriter(MemoryStore()) as writer:
            self.assertTrue(writer.submit(base))
            writer.flush(timeout=2)
            with self.assertRaises(cp.StaleCheckpointError):
                writer.submit(missing_parent)


if __name__ == "__main__":
    unittest.main()
