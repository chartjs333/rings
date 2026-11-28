#!/usr/bin/env python3
"""Create deterministic, entirely synthetic fixtures for the EEG/RINGS pipeline.

No human EEG, participant information or anatomical electrode locations are
included. The tiny graph and fake geometry are for software smoke tests only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

STIMULUS_ID = 720575940624963786
CHANNELS = (
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8',
    'FC5', 'FC1', 'FC2', 'FC6', 'T7', 'C3', 'Cz',
    'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6', 'P7',
    'P3', 'Pz', 'P4', 'P8', 'O1', 'Oz', 'O2',
)
SAMPLE_RATE_HZ = 1000
SAMPLES = 40


def write_csv(path: Path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def write_graph(path: Path):
    ids = [STIMULUS_ID, *range(1001, 1008)]
    # Incoming edges by destination: branch 0->1,2; merge 1,2->3; chain 3->7.
    row = [0, 0, 1, 2, 4, 5, 6, 7, 8]
    pre = [0, 0, 1, 2, 3, 4, 5, 6]
    weights = [1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0]
    with path.open('wb') as handle:
        handle.write(b'RINGSCSR')
        handle.write(struct.pack('<QQ', len(ids), len(pre)))
        handle.write(struct.pack('<8Q', *ids))
        handle.write(struct.pack('<9Q', *row))
        handle.write(struct.pack('<8I', *pre))
        handle.write(struct.pack('<8d', *weights))
    return ids


def montage_rows():
    """Fake hemisphere in millimetres. Labels do NOT imply 10-20 geometry."""
    positions = []
    other = 0
    golden_fraction = (math.sqrt(5.0) - 1.0) / 2.0
    for channel in CHANNELS:
        if channel == 'Cz':
            point = (0.0, 0.0, 90.0)
        else:
            z = 15.0 + 60.0 * (other + 0.5) / 27.0
            radius = math.sqrt(90.0**2 - z*z)
            angle = 2.0 * math.pi * other * golden_fraction
            point = (radius*math.cos(angle), radius*math.sin(angle), z)
            other += 1
        positions.append([channel, *(f'{v:.6f}' for v in point), 'signal'])
    return positions


def recording_rows(group: str, subject_index: int):
    factors = (1.00, 0.97, 1.03, 0.99, 1.02, 0.98, 1.01, 0.96)
    factor = factors[subject_index]
    onset = 4 + subject_index % 2
    amplitudes = {'Cz': 40.0}
    amplitudes.update({'F3': 100.0, 'C3': 80.0} if group == 'A'
                      else {'F4': 100.0, 'C4': 80.0})
    for sample in range(SAMPLES):
        pulse = onset <= sample < onset + 12
        yield [f'{sample/SAMPLE_RATE_HZ:.6f}', *(
            f'{factor*amplitudes.get(channel, 0.0) if pulse else 0.0:.6f}'
            for channel in CHANNELS
        )]


def generate(output: Path, with_validation: bool = False, overwrite: bool = False):
    participants = [
        ('SYN_A01', 'A', 'discovery'), ('SYN_A02', 'A', 'discovery'),
        ('SYN_B01', 'B', 'discovery'), ('SYN_B02', 'B', 'discovery'),
    ]
    if with_validation:
        participants.extend([
            ('SYN_A03', 'A', 'validation'), ('SYN_A04', 'A', 'validation'),
            ('SYN_B03', 'B', 'validation'), ('SYN_B04', 'B', 'validation'),
        ])
    planned = [output/name for name in (
        '.rings-eeg-synthetic', 'montage.csv', 'manifest.csv', 'graph.bin', 'DEMO.json')]
    planned += [output/'recordings'/f'{participant}_demo.csv'
                for participant, _, _ in participants]
    occupied = [str(path) for path in planned if path.exists()]
    if occupied and not overwrite:
        raise FileExistsError('Demo output already exists; choose a new --out directory '
                              'or use --overwrite for generated files: '+occupied[0])
    output.mkdir(parents=True, exist_ok=True)
    (output/'recordings').mkdir(exist_ok=True)
    (output/'.rings-eeg-synthetic').write_text(
        'Entirely synthetic EEG/RINGS software fixtures. No real participants.\n',
        encoding='utf-8')
    write_csv(output/'montage.csv',
              ['channel', 'x_mm', 'y_mm', 'z_mm', 'role'], montage_rows())
    ids = write_graph(output/'graph.bin')
    manifest = []
    for index, (participant, group, split) in enumerate(participants):
        relative = f'recordings/{participant}_demo.csv'
        write_csv(output/relative, ['time_s', *CHANNELS], recording_rows(group, index))
        manifest.append([participant, f'{participant}_demo', group, relative, split])
    write_csv(output/'manifest.csv',
              ['participant_id', 'recording_id', 'group', 'path', 'split'], manifest)
    metadata = {
        'kind': 'entirely_synthetic_software_fixture',
        'real_participants': False,
        'real_eeg': False,
        'real_electrode_geometry': False,
        'graph': 'eight artificial nodes and eight artificial edges; not FlyWire',
        'stimulus_id': str(STIMULUS_ID),
        'node_ids': [str(value) for value in ids],
        'nodes': len(ids), 'edges': 8,
        'channels': list(CHANNELS),
        'signal_units': 'microvolts',
        'sample_rate_hz': SAMPLE_RATE_HZ,
        'sample_count': SAMPLES,
        'sample_times_seconds': '0.000 through 0.039 in steps of 0.001',
        'recording_duration_ms': 40,
        'pulse_duration_ms': 12,
        'pulse_onset_ms_by_recording': {
            row[1]: 4 + i % 2 for i, row in enumerate(manifest)
        },
        'reference': 'as_recorded; arbitrary generated values with no hardware reference',
        'montage': 'artificial radius-90-mm hemisphere; Cz at (0,0,90); NOT a 10-20 montage',
        'recommended_run': {'anchor': 'Cz', 'threshold': 0.001, 'min_duration_ms': 5,
                            'scale_uv': 100, 'reference': 'as_recorded'},
        'participants_per_group_per_split': 2,
        'splits': ['discovery', 'validation'] if with_validation else ['discovery'],
        'expected_exclusive_channels_by_group': {'A': ['F3', 'C3'], 'B': ['F4', 'C4']},
        'expected_shared_channel': 'Cz',
        'always_zero_channels': [c for c in CHANNELS if c not in {'F3', 'C3', 'F4', 'C4', 'Cz'}],
        'interpretation': 'Designed to verify data plumbing and group rules only; '
                          'not a clinical classifier or independent biological evidence.',
    }
    metadata['sha256'] = {str(path.relative_to(output)).replace('\\', '/'):
                          hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in planned if path.name != 'DEMO.json'}
    (output/'DEMO.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+'\n',
                                    encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--with-validation', action='store_true',
                        help='Add disjoint synthetic participant IDs for the validation split')
    parser.add_argument('--overwrite', action='store_true',
                        help='Replace only the known generated demo files at --out')
    args = parser.parse_args()
    result = generate(args.out, args.with_validation, args.overwrite)
    print(json.dumps({'out': str(args.out), 'synthetic': True,
                      'recordings': 8 if args.with_validation else 4,
                      'channels': len(CHANNELS), 'samples_per_recording': SAMPLES,
                      'nodes': result['nodes'], 'edges': result['edges']}, indent=2))


if __name__ == '__main__':
    main()
