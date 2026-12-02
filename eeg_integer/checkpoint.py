"""Exact per-patient integer checkpoints and disjoint-channel delta reduction.

This module never averages patients, changes numeric profiles, or parallelizes
dependent time steps.  A delta is a set of channel-owned int64 additions to an
int32 base, with checked bounds; dense target replacements are used when smaller.

Each durable generation is independently readable.  Unchanged channel blocks may
be hardlinked from the preceding generation, while changed blocks are rewritten.
There are no delta chains and only the two newest valid generations are retained.
Files are immutable once committed.  Hardlinks save writes and disk space, but
are not a second physical backup: damage to a shared block can damage both links.

Capture a consistent snapshot at a simulation-step boundary, normally every 300
seconds of monotonic wall time.  The caller must pause computation *before*
waiting for checkpoint I/O on thermal shutdown.  No disk operation belongs in
the thermal-pause critical path.  AsyncCheckpointWriter owns a copy of each
accepted snapshot, with at most one write in flight and one pending snapshot.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import threading
import time
from typing import Any, Iterable, Mapping
import uuid

import numpy as np


_I32 = np.dtype("<i4")
_I64 = np.dtype("<i8")
_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_FIELD = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,95}\Z")
_GEN = re.compile(r"gen-(\d{20})-([0-9a-f]{64})\Z")
_BLOCK_MAGIC = b"RINGI1CB"
_BLOCK_HEADER = struct.Struct("<8sI")


class CheckpointError(ValueError):
    """An invalid checkpoint, delta, lineage, or asynchronous write."""


class StaleCheckpointError(CheckpointError):
    """The expected parent is no longer the current state."""


class IdentityMismatchError(CheckpointError):
    """A patient, graph, input, or complete numeric profile differs."""


@dataclass(frozen=True)
class Identity:
    patient_id: str
    graph_sha256: str
    input_sha256: str
    profile_sha256: str

    def as_dict(self) -> dict[str, str]:
        return {
            "patient_id": self.patient_id,
            "graph_sha256": self.graph_sha256,
            "input_sha256": self.input_sha256,
            "profile_sha256": self.profile_sha256,
        }


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CheckpointError("metadata must be finite JSON data") from exc


def _identity(value: Identity | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, Identity):
        value = value.as_dict()
    if not isinstance(value, Mapping) or not value:
        raise IdentityMismatchError("a nonempty complete identity is required")
    if any(not isinstance(key, str) for key in value):
        raise IdentityMismatchError("identity keys must be strings")
    result = json.loads(_json_bytes(dict(value)))
    # A dict can carry additional profile/source metadata, but these four
    # identities are mandatory; profile_sha256 must cover preprocessing/scoring.
    for key in ("patient_id", "graph_sha256", "input_sha256", "profile_sha256"):
        if not isinstance(result.get(key), str) or not result[key]:
            raise IdentityMismatchError(f"missing identity field: {key}")
    for key in ("graph_sha256", "input_sha256", "profile_sha256"):
        if not _HEX.fullmatch(result[key]):
            raise IdentityMismatchError(f"{key} must be a lowercase SHA-256")
    return result


def _checked_int(value: Any, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise CheckpointError(f"{label} must be an integer")
    value = int(value)
    if value < minimum:
        raise CheckpointError(f"{label} must be >= {minimum}")
    return value


def _array(value: Any, dtype: np.dtype, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind != dtype.kind or array.dtype.itemsize != dtype.itemsize:
        raise CheckpointError(f"{label} must have dtype {dtype}")
    return np.ascontiguousarray(array, dtype=dtype)


@dataclass(frozen=True)
class PatientSnapshot:
    """A consistent per-patient state; arrays have channel as their first axis.

    Construction validates but does not necessarily copy contiguous input arrays.
    Do not mutate them while using a snapshot as a delta base or saving it.
    AsyncCheckpointWriter.submit copies accepted snapshots before returning.
    """

    identity: Identity | Mapping[str, Any]
    revision: int
    channel_tick: np.ndarray
    fields: Mapping[str, np.ndarray]
    parent_hash: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "identity", _identity(self.identity))
        object.__setattr__(self, "revision", _checked_int(self.revision, "revision"))
        if self.revision >= 10**20:
            raise CheckpointError("revision exceeds checkpoint filename range")
        ticks = _array(self.channel_tick, _I64, "channel_tick")
        if ticks.ndim != 1 or ticks.size == 0 or np.any(ticks < 0):
            raise CheckpointError("channel_tick must be a nonempty nonnegative int64 vector")
        object.__setattr__(self, "channel_tick", ticks)
        if not isinstance(self.fields, Mapping) or not self.fields:
            raise CheckpointError("at least one integer state field is required")
        fields = {}
        for name, value in sorted(self.fields.items()):
            if not isinstance(name, str) or not _FIELD.fullmatch(name):
                raise CheckpointError("invalid state field name")
            array = _array(value, _I32, f"field {name}")
            if array.ndim < 1 or array.shape[0] != ticks.size:
                raise CheckpointError(f"field {name} must have channel as its first axis")
            fields[name] = array
        object.__setattr__(self, "fields", fields)
        if self.parent_hash is not None and not _HEX.fullmatch(self.parent_hash):
            raise CheckpointError("parent_hash must be a lowercase SHA-256 or None")

    @property
    def channel_count(self) -> int:
        return int(self.channel_tick.size)


Snapshot = PatientSnapshot


def copy_snapshot(snapshot: PatientSnapshot) -> PatientSnapshot:
    return PatientSnapshot(snapshot.identity, snapshot.revision,
                           snapshot.channel_tick.copy(),
                           {name: value.copy() for name, value in snapshot.fields.items()},
                           snapshot.parent_hash)


def _schema(snapshot: PatientSnapshot) -> list[dict[str, Any]]:
    return [{"name": name, "dtype": "<i4", "shape": list(value.shape)}
            for name, value in sorted(snapshot.fields.items())]


def snapshot_hash(snapshot: PatientSnapshot) -> str:
    """Hash identity, revision/parent, schema, ticks and every integer state bit."""
    header = _json_bytes({"version": 1, "identity": snapshot.identity,
                          "revision": snapshot.revision,
                          "parent_hash": snapshot.parent_hash,
                          "channels": snapshot.channel_count,
                          "fields": _schema(snapshot)})
    digest = hashlib.sha256(b"RINGS-INTEGER-STATE-1\0")
    digest.update(struct.pack("<Q", len(header)))
    digest.update(header)
    digest.update(np.ascontiguousarray(snapshot.channel_tick, dtype=_I64).tobytes())
    for _, value in sorted(snapshot.fields.items()):
        digest.update(np.ascontiguousarray(value, dtype=_I32).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class FieldDelta:
    channel: int
    field: str
    mode: str
    values: np.ndarray
    indices: np.ndarray | None = None


@dataclass(frozen=True)
class DeltaPatch:
    identity: Mapping[str, Any]
    base_hash: str
    base_revision: int
    target_revision: int
    channels: tuple[int, ...]
    channel_tick: np.ndarray
    schema: tuple[tuple[str, tuple[int, ...]], ...]
    changes: tuple[FieldDelta, ...]
    worker_id: str
    checksum: str

    @property
    def payload_bytes(self) -> int:
        return int(self.channel_tick.nbytes + sum(
            change.values.nbytes + (0 if change.indices is None else change.indices.nbytes)
            for change in self.changes))


def _delta_schema(snapshot: PatientSnapshot) -> tuple[tuple[str, tuple[int, ...]], ...]:
    return tuple((name, tuple(value.shape)) for name, value in sorted(snapshot.fields.items()))


def _patch_hash(patch: DeltaPatch) -> str:
    header = {"identity": patch.identity, "base_hash": patch.base_hash,
              "base_revision": patch.base_revision, "target_revision": patch.target_revision,
              "channels": patch.channels, "schema": patch.schema, "worker_id": patch.worker_id,
              "ticks_dtype": patch.channel_tick.dtype.str,
              "ticks_shape": patch.channel_tick.shape,
              "changes": [{"channel": item.channel, "field": item.field, "mode": item.mode,
                           "dtype": item.values.dtype.str, "shape": item.values.shape,
                           "indices_dtype": None if item.indices is None else item.indices.dtype.str,
                           "indices_shape": None if item.indices is None else item.indices.shape}
                          for item in patch.changes]}
    digest = hashlib.sha256(b"RINGS-INTEGER-DELTA-1\0" + _json_bytes(header))
    digest.update(patch.channel_tick.tobytes())
    for change in patch.changes:
        if change.indices is not None:
            digest.update(change.indices.tobytes())
        digest.update(change.values.tobytes())
    return digest.hexdigest()


def _channels(channels: Iterable[int] | None, count: int) -> tuple[int, ...]:
    result = tuple(range(count)) if channels is None else tuple(
        _checked_int(channel, "channel") for channel in channels)
    if not result or len(set(result)) != len(result) or any(channel >= count for channel in result):
        raise CheckpointError("channels must be nonempty, unique, and in range")
    return tuple(sorted(result))


def make_delta(base: PatientSnapshot, target: PatientSnapshot,
               channels: Iterable[int] | None = None,
               worker_id: str | None = None) -> DeltaPatch:
    """Build an exact shard against one common base; never subtract in int32."""
    if base.identity != target.identity:
        raise IdentityMismatchError("delta identities differ")
    if _delta_schema(base) != _delta_schema(target):
        raise CheckpointError("delta schemas differ")
    base_digest = snapshot_hash(base)
    if target.revision != base.revision + 1:
        raise StaleCheckpointError("delta target revision must be base revision + 1")
    if target.parent_hash not in (None, base_digest):
        raise StaleCheckpointError("delta target parent does not match its base")
    owned = _channels(channels, base.channel_count)
    ticks = target.channel_tick[list(owned)].copy()
    if np.any(ticks < base.channel_tick[list(owned)]):
        raise StaleCheckpointError("channel time cannot move backwards")
    changes = []
    for channel in owned:
        for name in sorted(base.fields):
            before = base.fields[name][channel].reshape(-1)
            after = target.fields[name][channel].reshape(-1)
            indices = np.flatnonzero(before != after).astype(_I64, copy=False)
            if indices.size == 0:
                continue
            # Sparse: int64 index + int64 exact difference. Dense: int32 target.
            if indices.size * 16 < after.nbytes:
                values = after[indices].astype(_I64) - before[indices].astype(_I64)
                changes.append(FieldDelta(channel, name, "add", values, indices))
            else:
                changes.append(FieldDelta(channel, name, "replace", after.copy()))
    label = worker_id if worker_id is not None else "channels:" + ",".join(map(str, owned))
    if not isinstance(label, str) or not label:
        raise CheckpointError("worker_id must be a nonempty string")
    patch = DeltaPatch(dict(base.identity), base_digest, base.revision, target.revision,
                       owned, ticks, _delta_schema(base), tuple(changes), label, "")
    return DeltaPatch(**{**patch.__dict__, "checksum": _patch_hash(patch)})


def reduce_deltas(base: PatientSnapshot, patches: Iterable[DeltaPatch],
                  expected_channels: Iterable[int] | None = None) -> PatientSnapshot:
    """Validate complete, disjoint channel coverage and apply exact integer deltas.

    The default requires every base channel exactly once. An explicit subset is
    permitted for a scheduler that intentionally leaves all other channels still.
    Patch order never changes the result. Duplicate worker/shard submissions are
    rejected rather than counted twice; durable commit replay is idempotent.
    """
    expected = set(_channels(expected_channels, base.channel_count))
    patches = tuple(patches)
    if not patches:
        raise CheckpointError("no delta shards supplied")
    base_digest = snapshot_hash(base)
    schema = _delta_schema(base)
    seen_channels: set[int] = set()
    seen_workers: set[str] = set()
    for patch in patches:
        if patch.identity != base.identity:
            raise IdentityMismatchError("cross-patient, graph, input, or profile delta")
        if patch.base_hash != base_digest or patch.base_revision != base.revision:
            raise StaleCheckpointError("stale delta base")
        if patch.target_revision != base.revision + 1:
            raise StaleCheckpointError("invalid delta target revision")
        if patch.schema != schema:
            raise CheckpointError("delta schema mismatch")
        if _patch_hash(patch) != patch.checksum:
            raise CheckpointError("delta payload checksum mismatch")
        owned = _channels(patch.channels, base.channel_count)
        if owned != patch.channels or seen_channels.intersection(owned):
            raise CheckpointError("overlapping or duplicate channel shard")
        if patch.worker_id in seen_workers:
            raise CheckpointError("duplicate worker shard")
        seen_workers.add(patch.worker_id)
        seen_channels.update(owned)
        ticks = _array(patch.channel_tick, _I64, "delta channel_tick")
        if ticks.shape != (len(owned),) or np.any(ticks < base.channel_tick[list(owned)]):
            raise StaleCheckpointError("invalid or backwards delta channel time")
    if seen_channels != expected:
        raise CheckpointError("delta shards must cover exactly the expected channels")
    fields = {name: value.copy() for name, value in base.fields.items()}
    ticks = base.channel_tick.copy()
    for patch in sorted(patches, key=lambda item: item.channels):
        ticks[list(patch.channels)] = patch.channel_tick
        changed: set[tuple[int, str]] = set()
        for change in patch.changes:
            key = (change.channel, change.field)
            if change.channel not in patch.channels or change.field not in fields or key in changed:
                raise CheckpointError("invalid or duplicate field delta")
            changed.add(key)
            # A slice preserves a writable view even for a scalar [C] field.
            destination = fields[change.field][change.channel:change.channel + 1].reshape(-1)
            if change.mode == "replace":
                values = _array(change.values, _I32, "replacement values")
                if change.indices is not None or values.shape != destination.shape:
                    raise CheckpointError("invalid dense replacement")
                destination[:] = values
            elif change.mode == "add":
                values = _array(change.values, _I64, "additive delta")
                indices = _array(change.indices, _I64, "delta indices")
                if (values.ndim != 1 or indices.shape != values.shape or indices.size == 0
                        or np.any(indices < 0) or np.any(indices >= destination.size)
                        or np.any(indices[1:] <= indices[:-1])):
                    raise CheckpointError("invalid sparse indices")
                old = destination[indices].astype(_I64)
                # Check before adding: even a forged INT64_MAX delta must not
                # overflow int64 and wrap before the int32 bounds check.
                if np.any(values < _I32_MIN - old) or np.any(values > _I32_MAX - old):
                    raise CheckpointError("integer delta addition would overflow int32")
                destination[indices] = (old + values).astype(_I32)
            else:
                raise CheckpointError("unknown delta mode")
    return PatientSnapshot(base.identity, base.revision + 1, ticks, fields, base_digest)


def _block_parts(snapshot: PatientSnapshot, channel: int):
    # Ticks live in the checksummed manifest, so advancing a silent channel does
    # not force unchanged neuron/metric arrays to be written again.
    yield _BLOCK_HEADER.pack(_BLOCK_MAGIC, channel)
    for _, value in sorted(snapshot.fields.items()):
        yield np.ascontiguousarray(value[channel], dtype=_I32).tobytes()


def _fsync_directory(path: Path) -> None:
    # Windows does not expose a portable directory fsync. Files are flushed and
    # the commit uses same-volume atomic rename; POSIX additionally syncs dirs.
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_bytes(path: Path, content: bytes) -> None:
    with path.open("xb") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())


class PatientCheckpointStore:
    """Atomic, checked, two-generation store for one exact patient identity."""

    def __init__(self, root: str | os.PathLike, identity: Identity | Mapping | None = None):
        self.root = Path(root)
        self.identity = None if identity is None else _identity(identity)
        self._lock = threading.RLock()
        self.last_recovery_errors: list[str] = []

    @contextmanager
    def _exclusive(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with self._lock, (self.root / ".writer.lock").open("a+b") as lockfile:
            lockfile.seek(0, os.SEEK_END)
            if lockfile.tell() == 0:
                lockfile.write(b"\0")
                lockfile.flush()
            lockfile.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lockfile.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lockfile.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                lockfile.seek(0)
                if os.name == "nt":
                    msvcrt.locking(lockfile.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lockfile.fileno(), fcntl.LOCK_UN)

    def _paths(self) -> list[Path]:
        if not self.root.exists():
            return []
        return sorted((path for path in self.root.iterdir() if _GEN.fullmatch(path.name)),
                      key=lambda path: path.name, reverse=True)

    def _cleanup_temporary(self) -> None:
        # Called only under the process/file writer lock. No live writer can own
        # one of these staging paths, so crash leftovers cannot accumulate.
        for path in self.root.iterdir():
            if not path.name.startswith((".tmp-generation-", ".tmp-current-")):
                continue
            if path.is_symlink() or not path.is_dir():
                path.unlink()
            else:
                shutil.rmtree(path)

    def _read(self, path: Path, expected: dict | None, *, check_name: bool = True):
        if path.is_symlink() or not path.is_dir():
            raise CheckpointError("generation must be a real directory")
        manifest_path = path / "manifest.json"
        if manifest_path.is_symlink() or manifest_path.stat().st_size > 16 * 1024 * 1024:
            raise CheckpointError("invalid manifest file")
        payload = manifest_path.read_bytes()
        checksum_path = path / "manifest.sha256"
        if checksum_path.is_symlink() or checksum_path.stat().st_size != 65:
            raise CheckpointError("invalid manifest checksum file")
        checksum = checksum_path.read_text(encoding="ascii").strip()
        if not _HEX.fullmatch(checksum) or hashlib.sha256(payload).hexdigest() != checksum:
            raise CheckpointError("manifest checksum mismatch")
        manifest = json.loads(payload)
        if manifest.get("format") != "RINGS-INTEGER-CHECKPOINT" or manifest.get("version") != 1:
            raise CheckpointError("unsupported checkpoint format")
        identity = _identity(manifest["identity"])
        if expected is not None and identity != expected:
            raise IdentityMismatchError("checkpoint identity mismatch")
        count = _checked_int(manifest["channel_count"], "channel_count", 1)
        blocks = manifest["blocks"]
        if not isinstance(blocks, list) or len(blocks) != count:
            raise CheckpointError("invalid channel block count")
        tick_values = manifest["channel_tick"]
        if not isinstance(tick_values, list) or len(tick_values) != count:
            raise CheckpointError("invalid channel ticks")
        tick_values = [_checked_int(value, "channel tick") for value in tick_values]
        if any(value > np.iinfo(np.int64).max for value in tick_values):
            raise CheckpointError("channel tick exceeds int64")
        specs = manifest["fields"]
        if not isinstance(specs, list) or not specs:
            raise CheckpointError("invalid field schema")
        shapes = {}
        expected_size = _BLOCK_HEADER.size
        for spec in specs:
            name, dtype, shape = spec["name"], spec["dtype"], spec["shape"]
            if not isinstance(name, str) or not _FIELD.fullmatch(name) or name in shapes or dtype != "<i4":
                raise CheckpointError("invalid field schema")
            if not isinstance(shape, list) or not shape:
                raise CheckpointError("invalid field shape")
            shape = tuple(_checked_int(item, "dimension") for item in shape)
            if shape[0] != count:
                raise CheckpointError("field channel count mismatch")
            shapes[name] = shape
            expected_size += math.prod(shape[1:]) * 4
        if list(shapes) != sorted(shapes):
            raise CheckpointError("field schema must be sorted")
        # Validate lengths/paths before allocating arrays from untrusted metadata.
        for channel, block in enumerate(blocks):
            digest = block["sha256"]
            expected_name = f"channel-{channel:05d}-{digest}.bin"
            if (not isinstance(digest, str) or not _HEX.fullmatch(digest)
                    or block["channel"] != channel or block["name"] != expected_name
                    or block["size"] != expected_size):
                raise CheckpointError("invalid channel block metadata")
            source = path / expected_name
            if source.is_symlink() or not source.is_file() or source.stat().st_size != expected_size:
                raise CheckpointError("missing or truncated channel block")
        ticks = np.asarray(tick_values, dtype=_I64)
        fields = {name: np.empty(shape, dtype=_I32) for name, shape in shapes.items()}
        for channel, block in enumerate(blocks):
            content = (path / block["name"]).read_bytes()
            if hashlib.sha256(content).hexdigest() != block["sha256"]:
                raise CheckpointError("channel block checksum mismatch")
            magic, saved_channel = _BLOCK_HEADER.unpack_from(content)
            if magic != _BLOCK_MAGIC or saved_channel != channel:
                raise CheckpointError("invalid channel block header")
            offset = _BLOCK_HEADER.size
            for name, shape in shapes.items():
                elements = math.prod(shape[1:])
                fields[name][channel] = np.frombuffer(content, dtype=_I32,
                                                       count=elements, offset=offset).reshape(shape[1:])
                offset += elements * 4
        snapshot = PatientSnapshot(identity, manifest["revision"], ticks, fields,
                                   manifest["parent_hash"])
        digest = snapshot_hash(snapshot)
        if (digest != manifest["state_sha256"]
                or (check_name and path.name != f"gen-{snapshot.revision:020d}-{digest}")):
            raise CheckpointError("state hash or generation name mismatch")
        return snapshot, manifest

    def _latest(self, expected: dict | None):
        self.last_recovery_errors = []
        paths = self._paths()
        for path in paths:
            try:
                snapshot, manifest = self._read(path, expected)
                return path, snapshot, manifest
            except (OSError, ValueError, TypeError, KeyError, struct.error) as exc:
                self.last_recovery_errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
        if paths:
            raise CheckpointError("no valid checkpoint remains: " + "; ".join(self.last_recovery_errors))
        return None

    def load_latest(self, expected_identity: Identity | Mapping | None = None) -> PatientSnapshot | None:
        expected = self.identity if expected_identity is None else _identity(expected_identity)
        if self.identity is not None and expected != self.identity:
            raise IdentityMismatchError("store and requested identity differ")
        if not self.root.exists():
            return None
        with self._exclusive():
            self._cleanup_temporary()
            latest = self._latest(expected)
            if latest is not None:
                # A crash after the directory commit but before pointer/rotation
                # may leave three complete generations; finish retention here.
                self._rotate(latest[1].identity)
            return None if latest is None else latest[1]

    def _rotate(self, expected: dict) -> None:
        valid = 0
        for path in self._paths():
            try:
                self._read(path, expected)
                valid += 1
                retain = valid <= 2
            except (OSError, ValueError, TypeError, KeyError, struct.error):
                retain = False
            if not retain:
                if path.is_symlink() or not path.is_dir():
                    path.unlink()
                else:
                    shutil.rmtree(path)
        _fsync_directory(self.root)

    def _save_locked(self, snapshot: PatientSnapshot) -> Path:
        self._cleanup_temporary()
        expected = _identity(snapshot.identity)
        if self.identity is not None and self.identity != expected:
            raise IdentityMismatchError("snapshot does not belong to this patient store")
        latest = self._latest(expected)
        digest = snapshot_hash(snapshot)
        if latest is not None:
            old_path, previous, old_manifest = latest
            previous_digest = snapshot_hash(previous)
            if snapshot.revision == previous.revision and digest == previous_digest:
                self._rotate(expected)
                return old_path
            if snapshot.revision != previous.revision + 1 or snapshot.parent_hash != previous_digest:
                raise StaleCheckpointError("checkpoint must be the immediate child of current state")
            if _delta_schema(snapshot) != _delta_schema(previous):
                raise CheckpointError("checkpoint schema cannot change within a run")
            if np.any(snapshot.channel_tick < previous.channel_tick):
                raise StaleCheckpointError("checkpoint channel time cannot move backwards")
        else:
            old_path, old_manifest = None, None
        temporary = self.root / (".tmp-generation-" + uuid.uuid4().hex)
        temporary.mkdir()
        destination = self.root / f"gen-{snapshot.revision:020d}-{digest}"
        try:
            blocks = []
            for channel in range(snapshot.channel_count):
                parts = tuple(_block_parts(snapshot, channel))
                block_digest = hashlib.sha256()
                for part in parts:
                    block_digest.update(part)
                block_hash = block_digest.hexdigest()
                name = f"channel-{channel:05d}-{block_hash}.bin"
                target = temporary / name
                linked = False
                if old_manifest is not None and old_manifest["blocks"][channel]["sha256"] == block_hash:
                    source = old_path / old_manifest["blocks"][channel]["name"]
                    try:
                        os.link(source, target)
                        linked = True
                    except OSError:
                        # Same-volume hardlinks may be unsupported on a selected
                        # filesystem. Copying is slower but remains self-contained.
                        pass
                if not linked:
                    with target.open("xb") as output:
                        for part in parts:
                            output.write(part)
                        output.flush()
                        os.fsync(output.fileno())
                blocks.append({"channel": channel, "name": name, "sha256": block_hash,
                               "size": sum(map(len, parts))})
            manifest = {"format": "RINGS-INTEGER-CHECKPOINT", "version": 1,
                        "identity": expected, "revision": snapshot.revision,
                        "parent_hash": snapshot.parent_hash,
                        "channel_count": snapshot.channel_count,
                        "channel_tick": [int(value) for value in snapshot.channel_tick],
                        "fields": _schema(snapshot),
                        "state_sha256": digest, "blocks": blocks}
            content = _json_bytes(manifest)
            _write_bytes(temporary / "manifest.json", content)
            _write_bytes(temporary / "manifest.sha256", hashlib.sha256(content).hexdigest().encode() + b"\n")
            _fsync_directory(temporary)
            # Verify bytes read back from disk before the atomic commit point.
            self._read(temporary, expected, check_name=False)
            if destination.exists():
                # A damaged generation with exactly this name can remain after
                # fallback. It must not block a verified rewrite of the same state.
                try:
                    self._read(destination, expected)
                except (OSError, ValueError, TypeError, KeyError, struct.error):
                    shutil.rmtree(destination)
                else:
                    raise CheckpointError("unexpected existing generation")
            os.replace(temporary, destination)
            _fsync_directory(self.root)
            self._read(destination, expected)
            pointer = self.root / (".tmp-current-" + uuid.uuid4().hex)
            try:
                _write_bytes(pointer, _json_bytes({"generation": destination.name,
                                                   "revision": snapshot.revision,
                                                   "state_sha256": digest}))
                os.replace(pointer, self.root / "CURRENT.json")
                _fsync_directory(self.root)
            finally:
                if pointer.exists():
                    pointer.unlink()
            self._rotate(expected)
            self.identity = expected
            return destination
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def save(self, snapshot: PatientSnapshot) -> Path:
        """Commit a consistent snapshot; identical current-state replay is a no-op."""
        with self._exclusive():
            return self._save_locked(snapshot)

    def commit_patches(self, base: PatientSnapshot, patches: Iterable[DeltaPatch],
                       expected_channels: Iterable[int] | None = None) -> PatientSnapshot:
        """Reduce, compare the durable parent, then atomically apply; replay is safe."""
        result = reduce_deltas(base, patches, expected_channels)
        with self._exclusive():
            latest = self._latest(_identity(base.identity))
            if latest is None:
                raise StaleCheckpointError("commit_patches requires a durable base")
            current_hash = snapshot_hash(latest[1])
            if current_hash == snapshot_hash(result):
                return latest[1]
            if current_hash != snapshot_hash(base):
                raise StaleCheckpointError("durable parent changed before delta apply")
            self._save_locked(result)
            return result


CheckpointStore = PatientCheckpointStore


class AsyncCheckpointWriter:
    """One active write plus one pending owned snapshot; full queue returns False.

    Parents are never dropped or coalesced. The caller must retain its last
    accepted base when submit returns False and retry a correctly linked child.
    Any disk error becomes observable from submit/flush/close/raise_if_failed.
    """

    def __init__(self, store: PatientCheckpointStore):
        self.store = store
        self._condition = threading.Condition()
        self._pending: PatientSnapshot | None = None
        self._inflight = False
        self._closed = False
        self._error: BaseException | None = None
        self._last_accepted: tuple[int, str, dict] | None = None
        self._thread = threading.Thread(target=self._run, name="rings-integer-checkpoint", daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._condition:
            return self._inflight or self._pending is not None

    @property
    def error(self) -> BaseException | None:
        with self._condition:
            return self._error

    def raise_if_failed(self) -> None:
        with self._condition:
            if self._error is not None:
                raise CheckpointError("asynchronous checkpoint write failed") from self._error

    def submit(self, snapshot: PatientSnapshot) -> bool:
        with self._condition:
            self.raise_if_failed()
            if self._closed:
                raise CheckpointError("checkpoint writer is closed")
            if self._pending is not None:
                return False
            digest = snapshot_hash(snapshot)
            if self._last_accepted is not None:
                revision, parent_digest, identity = self._last_accepted
                if snapshot.identity != identity:
                    raise IdentityMismatchError("async writer cannot mix patients")
                if snapshot.revision == revision and digest == parent_digest:
                    return True
                if snapshot.revision != revision + 1 or snapshot.parent_hash != parent_digest:
                    raise StaleCheckpointError("async snapshot must follow the last accepted parent")
            owned = copy_snapshot(snapshot)
            self._pending = owned
            self._last_accepted = (owned.revision, digest, dict(owned.identity))
            self._condition.notify_all()
            return True

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._pending is None:
                    return
                snapshot = self._pending
                self._pending = None
                self._inflight = True
                self._condition.notify_all()
            try:
                self.store.save(snapshot)
            except BaseException as exc:
                with self._condition:
                    self._error = exc
                    self._pending = None
                    self._inflight = False
                    self._closed = True
                    self._condition.notify_all()
                return
            with self._condition:
                self._inflight = False
                self._condition.notify_all()

    def flush(self, timeout: float | None = None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._inflight or self._pending is not None:
                self.raise_if_failed()
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("checkpoint flush timed out")
                self._condition.wait(remaining)
            self.raise_if_failed()

    def close(self, timeout: float | None = None) -> None:
        try:
            self.flush(timeout)
        finally:
            with self._condition:
                self._closed = True
                self._condition.notify_all()
            self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("checkpoint writer did not close")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
