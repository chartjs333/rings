"""Batched float64 EEG engine; invoked inside the recording staging directory."""
import argparse
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import struct
import time

import numpy as np

import events


def graph(path):
    with path.open("rb") as f:
        magic, n, m = struct.unpack("<8sQQ", f.read(24))
        if magic != b"RINGSCSR" or not 0 < n < 2**31 or path.stat().st_size != 32 + 16*n + 12*m:
            raise ValueError("Invalid graph header or length")
        ids, row, pre, weights = (np.fromfile(f, dtype, count) for dtype, count in
                                  [("<u8", n), ("<i8", n+1), ("<i4", m), ("<f8", m)])
    if (row[0] or row[-1] != m or np.any(row[1:] < row[:-1]) or
            np.any(pre < 0) or np.any(pre >= n) or not np.isfinite(weights).all()):
        raise ValueError("Invalid CSR entries")
    return ids, row, pre, weights


def trace_indices(path, ids):
    if path is None:
        return []
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    keys = [s for s in lines if s and not s.startswith("#")]
    if not keys or not all(s.isascii() and s.isdecimal() for s in keys):
        raise ValueError("Invalid trace IDs")
    index = {int(v): i for i, v in enumerate(ids)}
    indices = [index[int(s)] for s in keys]
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate trace ID")
    return indices


def write_topology(path, row, pre, flags):
    """Write each selected CSR edge once, tagged with its 28 channel bits."""
    masks = np.zeros(flags.shape[1], dtype="<u4")
    for channel, active in enumerate(flags):
        masks |= active.astype("<u4") << channel
    with path.open("wb") as stream:
        stream.write(b"EEG2EDGE")
        for start in range(0, len(pre), 262144):
            stop = min(start + 262144, len(pre))
            indices = np.arange(start, stop, dtype="<u4")
            posts = np.searchsorted(row, indices, side="right") - 1
            common = masks[posts] & masks[pre[start:stop]]
            selected = common != 0
            np.column_stack((indices[selected], common[selected])).astype("<u4", copy=False).tofile(stream)


def source_counts(xp, state, out_degree):
    """Count silent sources and their CSR edges in the state read by this step."""
    silent = ~xp.any(state != 0, axis=1)
    return xp.count_nonzero(silent), xp.sum(silent * out_degree)


class StageTimes:
    """Record stream events in a bounded pool, collecting after each chunk is finished."""
    def __init__(self, cp):
        self.cp = cp
        self.pool = []
        self.records = []
        self.seconds = {}

    def launch(self, label, fn, *args):
        index = len(self.records)
        if index == len(self.pool):
            self.pool.append((self.cp.cuda.Event(), self.cp.cuda.Event()))
        start, end = self.pool[index]
        start.record()
        fn(*args)
        end.record()
        self.records.append(label)

    def collect(self):
        for label, (start, end) in zip(self.records, self.pool):
            elapsed = self.cp.cuda.get_elapsed_time(start, end) / 1000
            self.seconds[label] = self.seconds.get(label, 0.0) + elapsed
        self.records.clear()


# Refresh after 256 simulated steps to limit accumulation drift in the input cache.
DELTA_REBASE_STEPS = 256


class ChangeQueue:
    """Publish one source index and a mask of changed EEG channels per source."""
    def __init__(self, cp, source, options, row, pre, weights, shape, delta, timer):
        from scipy.sparse import csr_matrix
        n, channels = shape
        assert channels == 28
        self.delta = delta
        self.timer = timer
        # A single weighted transpose keeps every outgoing weight aligned with its target.
        values = weights if delta else np.ones(len(pre), dtype=np.uint8)
        outgoing = csr_matrix((values, pre, row), shape=(n, n)).tocsc()
        self.offsets = cp.asarray(outgoing.indptr, dtype=cp.int64)
        self.targets = cp.asarray(outgoing.indices, dtype=cp.int32)
        self.weights = cp.asarray(outgoing.data) if delta else None
        self.n = np.int32(n)
        self.items = cp.empty((n, 2), dtype=cp.int32)
        self.count = cp.empty(1, dtype=cp.int32)
        self.dirty = cp.zeros(n, dtype=cp.uint32)
        self.cached = cp.zeros(shape, dtype=cp.float64)
        self.publish = cp.RawKernel(source, "publish_changes", options=options)
        name = "scatter_deltas" if delta else "deliver_changes"
        self.deliver = cp.RawKernel(source, name, options=options)
        self.refresh = cp.RawKernel(source, "refresh_projection", options=options)
        self.blocks = (n + 7) // 8
        if timer is not None:
            for kernel in (self.publish, self.deliver, self.refresh):
                kernel.compile()

    def publish_sources(self, current, previous):
        self.count.fill(0)
        if not self.delta:
            self.dirty.fill(0)
        self.publish((self.blocks,), (256,), (self.n, current, previous, self.count, self.items))

    def notify(self, current, previous):
        args = (self.count, self.items, self.offsets, self.targets)
        if self.delta:
            args += (self.weights, current, previous, self.cached)
            grid = (min(int(self.n), 2048),)
        else:
            args += (self.dirty,)
            grid = (min(self.blocks, 256),)
        if self.timer is None:
            self.publish_sources(current, previous)
            self.deliver(grid, (256,), args)
        else:
            self.timer.launch("publish", self.publish_sources, current, previous)
            self.timer.launch("scatter_delta" if self.delta else "deliver_notifications",
                              self.deliver, grid, (256,), args)

    def refresh_inputs(self, graph, current, all_rows):
        args = (self.n, *graph, current, self.cached, self.dirty, np.int32(all_rows))
        if self.timer is None:
            self.refresh((self.blocks,), (256,), args)
        else:
            self.timer.launch("rebase" if all_rows else "refresh_dirty_inputs",
                              self.refresh, (self.blocks,), (256,), args)


def write_response_flags(prefix, flags, samples, minimum, threshold):
    channels, nodes = flags.shape
    with open(str(prefix) + ".responses.bin", "wb") as out:
        out.write(struct.pack("<8sIIIId", b"RINGSEGR", nodes, channels, samples, minimum, threshold))
        np.asarray(flags, dtype=np.uint8).tofile(out)


def simulate_maps(cp, args, row, pre, weights, drive, stimulus):
    from scipy.sparse import csr_matrix
    samples, channels = drive.shape
    nodes = len(row) - 1
    warmup = getattr(args, "warmup_ms", 0)
    if not 0 <= warmup < samples:
        raise ValueError("Map warmup must leave at least one scored tick")
    if not 1 <= args.min_duration_ms <= np.iinfo(np.int32).max:
        raise ValueError("Invalid response duration")
    shape = (nodes, channels)
    source = (Path(__file__).with_name("matrix.cu").read_text() + "\n" +
              Path(__file__).with_name("maps.cu").read_text())
    step = cp.RawKernel(source, "maps_step", options=("--fmad=false",))
    deliver = cp.RawKernel(source, "maps_deliver", options=("--fmad=false",))
    # Every outgoing entry carries the position of that same edge in the original CSR.
    outgoing = csr_matrix((np.arange(len(pre), dtype=np.int64), pre, row),
                          shape=(nodes, nodes)).tocsc()
    out_graph = (cp.asarray(outgoing.indptr, dtype=cp.int64),
                 cp.asarray(outgoing.indices, dtype=cp.int32), cp.asarray(outgoing.data))
    del outgoing
    incoming = tuple(cp.asarray(x) for x in (row, pre, weights))
    old, new, phase, cached = (cp.zeros(shape, dtype=cp.float64) for _ in range(4))
    streak = cp.zeros(shape, dtype=cp.int32)
    dirty = cp.zeros(nodes, dtype=cp.uint32)
    occupied = cp.zeros((len(pre) + 31) // 32, dtype=cp.uint32)
    events_buffer = cp.empty((nodes, 4), dtype=cp.int32)
    count = cp.empty(1, dtype=cp.int32)
    invalid = cp.zeros(1, dtype=cp.int32)
    blocks = (nodes + 7) // 8
    settings = (np.int32(stimulus), np.float64(args.threshold), np.int32(args.min_duration_ms))
    print("EEG2 backend: queue (maps only)", flush=True)
    start = time.perf_counter()
    last_report = start
    for begin in range(0, samples, 256):
        chunk = drive[begin:begin+256]
        if not np.isfinite(chunk).all():
            raise ValueError("Nonfinite EEG input")
        inputs = cp.asarray(chunk)
        for t in range(len(chunk)):
            if warmup and begin + t == warmup:
                # Qualifications start here. Physical states and pending notifications continue.
                streak.fill(0)
            count.fill(0)
            step((blocks,), (256,), (np.int32(nodes), *incoming, old, new, phase, inputs[t],
                                      *settings, streak, dirty, occupied, cached, count, events_buffer, invalid))
            if begin + t + 1 < samples:
                deliver((min(blocks, 256),), (256,),
                        (count, events_buffer, *out_graph, dirty, occupied))
            old, new = new, old
        if invalid.get()[0]:
            raise ArithmeticError("Nonfinite RINGS state")
        now = time.perf_counter()
        if now - last_report >= 60:
            done = begin + len(chunk)
            remaining = (now - start) * (samples - done) / done
            print(f"segment: {done / 1000:.1f}/{samples / 1000:.1f} EEG s, "
                  f"estimated remaining: {remaining / 60:.1f} min", flush=True)
            last_report = now
    elapsed = time.perf_counter() - start
    flags = (streak >= args.min_duration_ms).get().T
    write_response_flags(args.output, flags, samples - warmup, args.min_duration_ms, args.threshold)
    print(f"EEG2: {samples} steps, 28 channels together, {elapsed:.3f} simulation seconds")


def simulate(args):
    import cupy as cp
    ids, row, pre, weights = graph(args.graph)
    n = len(ids)
    matches = np.flatnonzero(ids == int(args.stimulus))
    if len(matches) != 1:
        raise ValueError("Expected one stimulus root")
    traced = trace_indices(args.trace_ids, ids)
    with args.drive.open("rb") as f:
        magic, samples, channels = struct.unpack("<8sII", f.read(16))
    if (magic != b"RINGSEEG" or channels != 28 or samples < 1 or
            args.drive.stat().st_size != 16 + samples*28*8):
        raise ValueError("Invalid EEG drive")
    drive = np.memmap(args.drive, "<f8", "r", offset=16, shape=(samples, 28))
    if getattr(args, "warmup_ms", 0) and not getattr(args, "maps_only", False):
        raise ValueError("--warmup-ms is supported only for --maps-only response flags")
    if getattr(args, "maps_only", False):
        if os.environ.get("RINGS_EEG2_BACKEND", "queue") != "queue":
            raise ValueError("--maps-only requires the queue backend")
        if args.profile_queue or args.profile_silence or args.trace_ids or args.trace or args.responders_csv:
            raise ValueError("--maps-only produces response flags without profiles or detailed traces")
        simulate_maps(cp, args, row, pre, weights, drive, matches[0])
        return
    backend = os.environ.get("RINGS_EEG2_BACKEND", "ordered")
    if backend not in ("ordered", "cusparse", "queue", "delta"):
        raise ValueError("Unknown RINGS_EEG2_BACKEND")
    if args.profile_queue and backend not in ("queue", "delta"):
        raise ValueError("--profile-queue requires queue or delta backend")
    if backend == "delta" and int(cp.cuda.Device().compute_capability) < 60:
        raise ValueError("Delta mode requires FP64 atomicAdd (CUDA compute capability 6.0 or later)")
    timer = StageTimes(cp) if args.profile_queue else None
    use_sparse = backend == "cusparse"
    projected = use_sparse or backend == "delta" or args.profile_queue
    options = ("--fmad=false",) + (("-DUSE_PROJECTED_INPUT",) if projected else ())
    if backend == "queue":
        options += ("-DUSE_EVENT_QUEUE",)
    if backend == "delta":
        options += ("-DUSE_DELTA_QUEUE",)
    source = Path(__file__).with_name("matrix.cu").read_text()
    kernel = cp.RawKernel(source, "matrix_step", options=options)
    gpu_graph = tuple(cp.asarray(x) for x in (row, pre, weights))
    if use_sparse:
        from cupyx.scipy.sparse import csr_matrix
        if len(pre) >= 2**31:
            raise ValueError("cuSPARSE mode requires 32-bit CSR offsets")
        matrix = csr_matrix((gpu_graph[2], gpu_graph[1], gpu_graph[0].astype(cp.int32)), shape=(n, n))
    print(f"EEG2 backend: {backend}", flush=True)
    shape = (n, 28)
    old, new, phase, peak = (cp.zeros(shape, "d") for _ in range(4))
    queue = None
    if backend in ("queue", "delta"):
        queue = ChangeQueue(cp, source, options, row, pre, weights, shape, backend == "delta", timer)
    queue_args = (queue.dirty, queue.cached) if backend == "queue" else ()
    if timer is not None:
        kernel.compile()
    peak_step, first, above = (cp.zeros(shape, "int64") for _ in range(3))
    run, longest = (cp.zeros(shape, "int32") for _ in range(2))
    gate = cp.empty(shape, "uint8")
    peak_sum = np.zeros(28)
    peak_at = np.zeros(28, dtype=np.int64)
    integrated = np.zeros(28)
    nonzero = np.zeros(28, dtype=np.int64)
    active_steps = np.zeros_like(nonzero)
    start = time.perf_counter()
    prefix = str(args.output)
    with ExitStack() as stack:
        def writer(path):
            return csv.writer(stack.enter_context(open(path, "w", newline="", encoding="utf-8")))
        if args.profile_silence:
            out_degree = cp.asarray(np.bincount(pre, minlength=n))
            profile = writer(args.output.parent / "source_silence.csv")
            profile.writerow(("step_ms", "silent_nodes", "total_nodes", "skippable_edges", "total_edges"))
            skipped_total = 0
        if not args.group_only:
            journal = stack.enter_context(open(args.output.parent / "events.bin", "wb", buffering=1 << 20))
            journal.write(events.HEADER.pack(events.MAGIC, n, 28, samples, args.threshold))
        amplitudes = None
        if args.record_amplitudes:
            amplitudes = stack.enter_context(open(args.output.parent / "amplitudes.bin", "wb", buffering=1 << 20))
            amplitudes.write(events.HEADER.pack(events.AMP_MAGIC, n, 28, samples, args.threshold))
        if not args.group_only:
            packed_size = (n * 28 + 7) // 8
            previous_bits = cp.zeros(packed_size, dtype="uint8")
            batch_size = 16
            deltas = cp.empty((batch_size, packed_size), dtype="uint8")
        activity = stack.enter_context(open(prefix + ".activity.bin", "wb"))
        activity.write(struct.pack("<8sII", b"RINGSEGA", samples, 28))
        trace = writer(args.trace) if traced else None
        if trace:
            trace.writerow("channel step_ms root_id activity phase gate".split())
        for begin in range(0, samples, 256):
            chunk = drive[begin:begin+256]
            if not np.isfinite(chunk).all():
                raise ValueError("Nonfinite EEG input")
            inputs = cp.asarray(chunk)
            sums = cp.empty((len(chunk), 28), dtype="d")
            over = cp.empty_like(sums, dtype=bool)
            if args.profile_silence:
                counts = cp.empty((len(chunk), 2), dtype="int64")
            for t in range(len(chunk)):
                step = begin + t + 1
                if args.profile_silence:
                    counts[t, 0], counts[t, 1] = source_counts(cp, old, out_degree)
                if queue is not None and step > 1:
                    # After the swap old is the latest output and new is its predecessor.
                    if backend == "delta" and (step - 1) % DELTA_REBASE_STEPS == 0:
                        # Rebuild from the latest output instead of applying its delta twice.
                        queue.refresh_inputs(gpu_graph, old, all_rows=True)
                    else:
                        queue.notify(old, new)
                        if backend == "queue" and timer is not None:
                            queue.refresh_inputs(gpu_graph, old, all_rows=False)
                incoming = old
                if use_sparse:
                    incoming = cp.ascontiguousarray(matrix @ old)
                elif projected:
                    incoming = queue.cached
                state_args = (np.int32(n), *gpu_graph, incoming, new, phase,
                       gate, inputs[t], np.int32(matches[0]), np.float64(args.threshold),
                       np.int32(args.min_duration_ms), np.int64(step), peak, peak_step,
                       first, above, run, longest, *queue_args)
                if timer is None:
                    kernel(((n+7)//8,), (256,), state_args)
                else:
                    timer.launch("neuron_update", kernel, ((n+7)//8,), (256,), state_args)
                old, new = new, old
                cp.sum(old, axis=0, out=sums[t])
                active = old > args.threshold
                cp.any(active, axis=0, out=over[t])
                if amplitudes is not None:
                    # After swapping, new still contains the previous step.
                    changed = ((old != new) & (active | (new > args.threshold))).ravel()
                    indices = cp.flatnonzero(changed)
                    if indices.size:
                        events.write_amplitudes(amplitudes, step, indices.get(), old.ravel()[indices].get())
                if not args.group_only:
                    bits = cp.packbits(active.ravel())
                    slot = t % batch_size
                    deltas[slot] = previous_bits ^ bits
                    previous_bits = bits
                    if slot + 1 == batch_size or t + 1 == len(chunk):
                        for offset, delta in enumerate(deltas[:slot+1].get()):
                            events.write_step(journal, step - slot + offset, delta)
                if trace:
                    values, phases, gates = (x[traced].get() for x in (old, phase, gate))
                    for c in range(28):
                        for j, i in enumerate(traced):
                            trace.writerow((c, step, ids[i], values[j,c], phases[j,c], gates[j,c]))
            if args.profile_silence:
                host_counts = counts.get()
                skipped_total += int(host_counts[:, 1].sum())
                profile.writerows((begin + offset + 1, nodes, n, edges, len(pre))
                                  for offset, (nodes, edges) in enumerate(host_counts))
            totals = sums.get()
            if timer is not None:
                timer.collect()
            if not np.isfinite(totals).all():
                raise ArithmeticError("Nonfinite aggregate activity")
            activity.write(totals.astype("<f8", copy=False).tobytes())
            active_steps += over.get().sum(axis=0)
            for t, total in enumerate(totals):
                peak_at[total > peak_sum] = begin + t + 1
                np.maximum(peak_sum, total, out=peak_sum)
                integrated += total * .001
                nonzero += total > 0
        if not np.isfinite(integrated).all():
            raise ArithmeticError("Nonfinite activity integral")
        elapsed = time.perf_counter() - start
        flags = (first != 0).get().T
        write_response_flags(args.output, flags, samples, args.min_duration_ms, args.threshold)
        summary = writer(prefix + ".metrics.csv")
        summary.writerow("channel samples qualifying_nodes peak_aggregate_activity peak_aggregate_step_ms integrated_activity_seconds nonzero_activity_samples above_threshold_samples final_aggregate_activity simulation_seconds".split())
        for c in range(28):
            summary.writerow((c, samples, flags[c].sum(), peak_sum[c], peak_at[c], integrated[c],
                              nonzero[c], active_steps[c], totals[-1,c], elapsed/28))
        out = writer(args.responders_csv or args.output.parent / "responders.csv")
        out.writerow("channel root_id peak_activity peak_step_ms first_qualified_step_ms above_threshold_ms longest_run_ms final_activity".split())
        for c in range(28):
            ix = np.flatnonzero(flags[c])
            columns = [x[ix,c].get() for x in (peak, peak_step, first, above, longest, old)]
            out.writerows((c, *values) for values in zip(ids[ix], *columns))
        if not args.group_only:
            write_topology(args.output.parent / "topology.bin", row, pre, flags)
    if timer is not None:
        timings = dict(backend=backend, samples=samples, cuda_seconds=timer.seconds)
        (args.output.parent / "queue_timing.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
        print("GPU stage seconds:", json.dumps(timer.seconds, sort_keys=True))
    if args.profile_silence and len(pre):
        fraction = skipped_total / (samples * len(pre))
        print(f"skippable edges (mean over {samples} steps): {fraction:.2%}", flush=True)
    print(f"EEG2: {samples} steps, 28 channels together, {elapsed:.3f} simulation seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("graph", "drive", "output", "responders-csv", "trace", "trace-ids"):
        p.add_argument("--"+key, type=Path, required=key in ("graph","drive","output"))
    p.add_argument("--warmup-ms", type=int, default=0,
                   help="Initial maps-only ticks to simulate before starting response qualification")
    p.add_argument("--profile-queue", action="store_true")
    p.add_argument("--profile-silence", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--maps-only", action="store_true")
    modes.add_argument("--group-only", action="store_true")
    modes.add_argument("--record-amplitudes", action="store_true")
    p.add_argument("--threads", type=int)
    p.add_argument("--stimulus", required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--min-duration-ms", type=int, required=True)
    simulate(p.parse_args())
