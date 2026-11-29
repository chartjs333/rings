"""Threshold transitions: XOR masks of eight consecutive neuron/channel slots."""
import struct

import numpy as np

HEADER = struct.Struct("<8sIIId")
BLOCK = struct.Struct("<II")
ENTRY = np.dtype([("index", "<u4"), ("mask", "u1")])
MAGIC = b"EEG2EV01"


def write_step(stream, step, delta):
    indices = np.flatnonzero(delta)
    if indices.size:
        entries = np.empty(indices.size, dtype=ENTRY)
        entries["index"] = indices
        entries["mask"] = delta[indices]
        stream.write(BLOCK.pack(step, indices.size))
        stream.write(entries.tobytes())


def transitions(path, channel):
    """Yield (step, node index, active) for one channel. Step numbering starts at 1."""
    with path.open("rb") as stream:
        magic, nodes, channels, samples, _ = HEADER.unpack(stream.read(HEADER.size))
        if magic != MAGIC or channels != 28 or not 0 <= channel < channels:
            raise ValueError("Invalid events header or channel")
        state = np.zeros(nodes, dtype=bool)
        previous = 0
        while block := stream.read(BLOCK.size):
            step, count = BLOCK.unpack(block)
            if not previous < step <= samples or not 0 < count <= (nodes * channels + 7)//8:
                raise ValueError("Invalid events block")
            entries = np.fromfile(stream, dtype=ENTRY, count=count)
            if entries.size != count:
                raise ValueError("Truncated events block")
            previous = step
            for entry in entries:
                base = int(entry["index"]) * 8
                bit = (channel - base) % channels
                if bit < 8 and int(entry["mask"]) & (128 >> bit):
                    node = (base + bit) // channels
                    state[node] = not state[node]
                    yield step, node, bool(state[node])


AMP_MAGIC = b"EEG2AM01"
AMP_BLOCK = struct.Struct("<IQ")
AMP_ENTRY = np.dtype([("slot", "<u8"), ("value", "<f8")])


def write_amplitudes(stream, step, indices, values):
    entries = np.empty(len(indices), dtype=AMP_ENTRY)
    entries["slot"] = indices
    entries["value"] = values
    stream.write(AMP_BLOCK.pack(step, entries.size))
    stream.write(entries.tobytes())


def amplitude_changes(path, channel):
    """Yield (step, node index, float64 value), including the first value after exit."""
    with path.open("rb") as stream:
        magic, nodes, channels, samples, _ = HEADER.unpack(stream.read(HEADER.size))
        if magic != AMP_MAGIC or channels != 28 or not 0 <= channel < channels:
            raise ValueError("Invalid amplitude header or channel")
        previous = 0
        while block := stream.read(AMP_BLOCK.size):
            step, count = AMP_BLOCK.unpack(block)
            if not previous < step <= samples or not 0 < count <= nodes * channels:
                raise ValueError("Invalid amplitude block")
            entries = np.fromfile(stream, dtype=AMP_ENTRY, count=count)
            if entries.size != count:
                raise ValueError("Truncated amplitude block")
            previous = step
            for entry in entries[entries["slot"] % channels == channel]:
                yield step, int(entry["slot"]) // channels, float(entry["value"])
