#!/usr/bin/env python3
"""Export 28 genuine EEGLAB channel locations, without a template.

Example (only if the source documentation states millimetres):
  python eeg/extract_montage.py --set SYNTH001_bp_01_40_dc.set \
      --out montage.csv --montage-units mm --anchor Cz

Install dependencies using `python -m pip install -r eeg/requirements.txt`.
When the SET header has no explicit coordinate unit, the unit must be supplied;
alternatively, --relative retains native Cartesian XYZ without claiming mm.
MNE's radius-based 'auto' inference is deliberately not used. Coordinates in a
SET file may have been imported from a template: their presence does not prove
that the individual participant's electrodes were digitized.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import warnings

import mne
import numpy as np
from pymatreader import read_mat


UNIT_TO_METRES = {"m": 1.0, "dm": 0.1, "cm": 0.01, "mm": 0.001}
UNIT_ALIASES = {
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "dm": "dm", "decimeter": "dm", "decimetre": "dm",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
}
UNIT_FIELDS = ("coordinate_units", "coord_units", "loc_units", "montage_units", "units", "unit")
FRAME_FIELDS = ("coordinate_frame", "coord_frame", "coordframe")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def records(value):
    """Convert pymatreader's dict-of-lists/struct-array representations to rows."""
    if value is None:
        return []
    if isinstance(value, dict):
        labels = value.get("labels", [])
        if isinstance(labels, str):
            return [value]
        if labels is None:
            return []
        labels = list(labels) if isinstance(labels, (list, tuple)) else np.asarray(labels).reshape(-1).tolist()
        if not labels:
            return []
        result = []
        for index in range(len(labels)):
            row = {}
            for key, item in value.items():
                if isinstance(item, (list, tuple)) and len(item) == len(labels):
                    row[key] = item[index]
                elif isinstance(item, np.ndarray) and item.size == len(labels):
                    row[key] = np.asarray(item, dtype=object).reshape(-1)[index]
                else:
                    row[key] = item
            result.append(row)
        return result
    if isinstance(value, (list, tuple, np.ndarray)):
        result = []
        for item in np.asarray(value, dtype=object).reshape(-1):
            if not isinstance(item, dict):
                raise ValueError("Unsupported EEGLAB channel-location structure")
            result.append(item)
        return result
    raise ValueError("Unsupported EEGLAB channel-location structure")


def normalized_unit(value):
    return UNIT_ALIASES.get(str(value).strip().lower()) if isinstance(value, str) else None


def resolve_units(chaninfo, requested):
    declarations = {}
    unrecognized = {}
    for key in UNIT_FIELDS:
        if key not in chaninfo or np.size(chaninfo[key]) == 0:
            continue
        value = chaninfo[key]
        unit = normalized_unit(value)
        if unit:
            declarations[f"EEG.chaninfo.{key}"] = unit
        else:
            unrecognized[f"EEG.chaninfo.{key}"] = str(value)
    distinct = set(declarations.values())
    if len(distinct) > 1:
        raise ValueError("Conflicting explicit coordinate units in EEG.chaninfo")
    if requested not in (None, *UNIT_TO_METRES):
        raise ValueError("--montage-units must be m, dm, cm or mm; automatic scale guessing is disabled")
    if requested and distinct and requested not in distinct:
        raise ValueError("--montage-units conflicts with the coordinate units declared in EEG.chaninfo")
    if requested:
        return requested, "explicit_cli", declarations, unrecognized
    if distinct:
        return distinct.pop(), "explicit_set_header", declarations, unrecognized
    raise ValueError(
        "The SET file does not declare recognized physical coordinate units. "
        "Supply --montage-units m|dm|cm|mm only when documented for this data, "
        "use --relative for unscaled native coordinates, or use a separately measured montage; "
        "do not guess units from the channel labels."
    )


def frame_metadata(chaninfo):
    declarations = {}
    for key in FRAME_FIELDS:
        value = chaninfo.get(key)
        if isinstance(value, str) and value.strip():
            declarations[f"EEG.chaninfo.{key}"] = value.strip()
    compatible = {"head", "eeglab", "eeglab_xyz", "eeglab head", "unknown", "unspecified"}
    for value in declarations.values():
        if value.lower() not in compatible:
            raise ValueError(f"Unsupported declared source coordinate frame {value!r}; an explicit transform is required")
    nose = chaninfo.get("nosedir")
    if isinstance(nose, str) and nose.strip() and nose.strip().upper() not in ("+X", "X"):
        raise ValueError("EEGLAB chaninfo.nosedir is not +X; do not silently apply MNE's default axis convention")
    return {
        "source_frame_declarations": declarations,
        "source_frame_declared": bool(declarations) and all(
            value.lower() not in {"unknown", "unspecified"} for value in declarations.values()),
        "source_frame_verified_independently": False,
        "source_frame_if_undeclared": "not recorded; absolute head-frame provenance is unverified",
        "mne_coordinate_convention": "head axes; EEGLAB [X,Y,Z] -> MNE [-Y,X,Z]",
        "source_nosedir": str(nose) if isinstance(nose, str) else None,
        "use": "relative electrode distances; axis rotation does not change pairwise distances",
    }


def location(row, label, *, allow_origin=False):
    values = []
    for axis in ("X", "Y", "Z"):
        value = row.get(axis)
        if value is None or np.size(value) != 1:
            raise ValueError(f"Missing Cartesian {axis} coordinate for {label}")
        try:
            values.append(float(np.asarray(value).reshape(-1)[0]))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid {axis} coordinate for {label}") from error
    result = np.asarray(values, dtype=float)
    if not np.isfinite(result).all() or (not allow_origin and not np.any(result)):
        raise ValueError(f"Missing, zero-placeholder or nonfinite position for {label}")
    return result


def lookup_rows(rows):
    result = {}
    for row in rows:
        label = row.get("labels")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("SET contains a channel location without an explicit channel label")
        if label != label.strip() or label.casefold() in result:
            raise ValueError("Channel labels must be unique (case-insensitive) and contain no surrounding whitespace")
        result[label.casefold()] = row
    return result


def read_order(path):
    if path is None:
        return None
    values = [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
              if line.strip() and not line.lstrip().startswith("#")]
    if len(values) != 28 or len({value.casefold() for value in values}) != 28:
        raise ValueError("--channels must contain exactly 28 unique signal names, one per line")
    return values


def scalar_text(value, field):
    """EEGLAB represents absent optional strings as None or empty arrays."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, np.ndarray)):
        size = len(value) if isinstance(value, (list, tuple)) else value.size
        if not size:
            return ""
        if size != 1:
            raise ValueError(f"Expected a scalar text declaration for {field}")
        value = value[0] if isinstance(value, (list, tuple)) else value.reshape(-1)[0]
    if not isinstance(value, str):
        raise ValueError(f"Expected a scalar text declaration for {field}")
    return value.strip()


def channel_type(row):
    return scalar_text(row.get("type"), f"channel {row.get('labels')} type").lower() or "eeg"


def native_space(chaninfo, included):
    """Require compatible declarations; never infer a physical unit or frame."""
    groups = {"units": UNIT_FIELDS, "frame": FRAME_FIELDS, "nosedir": ("nosedir",)}
    declarations, common = {}, {}
    undeclared = {"", "unknown", "unspecified", "none"}
    for kind, fields in groups.items():
        values, evidence, described_rows = set(), {}, set()
        global_value = False
        for label, row in [("EEG.chaninfo", chaninfo), *included]:
            for field in fields:
                value = scalar_text(row.get(field), f"{label}.{field}")
                if value.casefold() in undeclared:
                    continue
                canonical = normalized_unit(value) if kind == "units" else None
                canonical = canonical or value.casefold()
                if kind == "nosedir":
                    canonical = canonical if canonical.startswith(("+", "-")) else "+"+canonical
                evidence[f"{label}.{field}"] = value
                values.add(canonical)
                if label == "EEG.chaninfo":
                    global_value = True
                else:
                    described_rows.add(label)
        if len(values) > 1:
            raise ValueError(f"Conflicting/mixed native coordinate {kind} declarations; one common Cartesian space is required")
        if described_rows and len(described_rows) != len(included) and not global_value:
            raise ValueError(f"Only some exported positions declare coordinate {kind}; a common native space is ambiguous")
        declarations[kind] = evidence
        common[kind] = next(iter(values), None)
    return declarations, common


def write_export(set_path, out_path, exported, metadata, axes):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["channel", *axes, "role"])
    for name, x, y, z, role in exported:
        writer.writerow([name, format(x, ".17g"), format(y, ".17g"), format(z, ".17g"), role])
    csv_bytes = buffer.getvalue().encode("utf-8")
    metadata = {**metadata, "csv_sha256": hashlib.sha256(csv_bytes).hexdigest()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = out_path.with_suffix(".json")
    if sidecar.resolve() == set_path.resolve():
        raise ValueError("Output sidecar must not overwrite the source")
    staged = []
    try:
        for target, payload in ((out_path, csv_bytes), (sidecar, (json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode("utf-8"))):
            with tempfile.NamedTemporaryFile(dir=out_path.parent, prefix=".montage-", delete=False) as handle:
                handle.write(payload)
                temporary = Path(handle.name)
            staged.append((temporary, target))
        for temporary, target in staged:
            temporary.replace(target)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
    return metadata


def extract_relative(set_path, out_path, eeg, chaninfo, rows, source_rows, selected, anchor, custom_order):
    canonical = {row["labels"].casefold(): row["labels"] for row in rows if channel_type(row) == "eeg"}
    if selected is None:
        selected = list(canonical.values())
    try:
        selected = [canonical[str(name).casefold()] for name in selected]
    except KeyError as error:
        raise ValueError(f"Selected channel is missing or is not an EEG signal: {error.args[0]}") from error
    if len(selected) != 28:
        raise ValueError(f"Expected 28 EEG signals, found {len(selected)}; use --channels to state the exact 28")
    included = [(name, source_rows[name.casefold()]) for name in selected]
    points = np.array([location(row, name, allow_origin=True) for name, row in included])
    with np.errstate(over="ignore", invalid="ignore"):
        centered = points - points[0]
    if not np.isfinite(centered).all():
        raise ValueError("Native coordinates overflow relative distance calculation")
    span = float(np.abs(centered).max())
    if not span or len(np.unique(points, axis=0)) != 28 or np.linalg.matrix_rank(centered/span) < 2:
        raise ValueError("Native signal positions are coincident, duplicate or geometrically collapsed")
    if not isinstance(anchor, str) or not anchor.strip():
        raise ValueError("--anchor must name an actual signal or supplied reference location")
    selected_by_key = {name.casefold(): i for i, name in enumerate(selected)}
    exported = [(name, *map(float, point), "signal") for name, point in zip(selected, points)]
    anchor_origin = "selected_recorded_signal"
    if anchor.casefold() in selected_by_key:
        index = selected_by_key[anchor.casefold()]
        anchor_name, anchor_point = selected[index], points[index]
    else:
        reference = source_rows.get(anchor.casefold())
        anchor_origin = "recorded_channel_not_selected_as_signal"
        if reference is None:
            reference = lookup_rows(records(chaninfo.get("nodatchans"))).get(anchor.casefold())
            anchor_origin = "EEG.chaninfo.nodatchans"
        if reference is None:
            raise ValueError(f"Anchor {anchor!r} has no actual location in the SET file; choose an actual channel with --anchor. No reference position will be invented.")
        anchor_name = reference["labels"]
        anchor_point = location(reference, anchor_name, allow_origin=True)
        if np.any(np.all(points == anchor_point, axis=1)):
            raise ValueError("Reference position duplicates a selected signal position")
        included.append((anchor_name, reference))
        exported.append((anchor_name, *map(float, anchor_point), "reference"))
    declarations, common = native_space(chaninfo, included)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = points - anchor_point
        distances = np.hypot(np.hypot(delta[:, 0], delta[:, 1]), delta[:, 2])
    if not np.isfinite(distances).all() or not float(distances.max()):
        raise ValueError("Native distances are nonfinite or all coincident at the anchor")
    trials = int(eeg.get("trials", 1))
    if trials < 1:
        raise ValueError("Invalid EEGLAB trial count")
    known_units = common["units"] if common["units"] in UNIT_TO_METRES else None
    metadata = {
        "schema": "rings-eeg-montage-v1", "source_file": set_path.name,
        "source_sha256": file_hash(set_path), "reader": "pymatreader.read_mat (EEGLAB Cartesian chanlocs)",
        "geometry_mode": "relative", "mne_used": False, "output_units": "native",
        "source_units": known_units or "native_unspecified", "native_units": known_units or "unspecified",
        "units_source": "explicit_set_declaration" if known_units else "unspecified",
        "physical_distance_units_claimed": False, "coordinate_scaling_applied": False,
        "source_declarations": declarations, "coordinate_columns": ["x_native", "y_native", "z_native"],
        "coordinate_frame": {"source_frame": common["frame"] or "unspecified",
                             "source_frame_verified_independently": False, "axes": "original EEGLAB X,Y,Z; no rotation/translation",
                             "common_space_basis": "One SET Cartesian location array and compatible global/per-position declarations; absent provenance is not independently verified"},
        "position_source": "actual SET Cartesian channel/reference locations; unscaled native space",
        "individual_digitization_verified": False,
        "position_provenance_note": "File locations may be individually digitized or imported. No standard positions, missing XYZ components, fiducials, units, or anatomical groups are inferred.",
        "recording_kind": "continuous" if trials == 1 else "epoched", "trials": trials,
        "signal_count": 28, "channel_order": selected,
        "selection": "explicit channel order" if custom_order else "EEG file order",
        "anchor": anchor_name, "anchor_source": anchor_origin, "reference_rows": len(exported)-28,
        "anchor_note": "Geometric distance anchor only; no EEG rereferencing or anchor inference.",
        "dmax_native": float(distances.max()), "offsets_normalized": (distances/distances.max()).tolist(),
        "distance_normalization": "distance(channel,anchor) / max distance over all 28 signals; invariant to common translation, rotation and uniform positive scale. No distance in mm is claimed.",
        "warnings": [] if known_units else ["Native coordinate units are unspecified; only dimensionless normalized distances may be interpreted."],
    }
    return write_export(set_path, out_path, exported, metadata, ("x_native", "y_native", "z_native"))


def extract_montage(set_path, out_path, *, channels=None, montage_units=None, anchor="Cz", relative=False):
    set_path, out_path = Path(set_path), Path(out_path)
    if out_path.suffix.lower() != ".csv":
        raise ValueError("--out must end in .csv; existing source/data files will not be overwritten")
    sidecar = out_path.with_suffix(".json")
    if out_path.exists() or sidecar.exists():
        raise ValueError("Output CSV or its JSON sidecar already exists; choose a new --out path")
    if not set_path.is_file():
        raise ValueError(f"SET file does not exist: {set_path}")
    if set_path.resolve() == out_path.resolve():
        raise ValueError("Output must not overwrite the input SET file")
    source = read_mat(set_path)
    eeg = source.get("EEG", source)
    if not isinstance(eeg, dict):
        raise ValueError("SET file does not contain an EEGLAB structure")
    chaninfo = eeg.get("chaninfo", {})
    if not isinstance(chaninfo, dict):
        chaninfo = {}
    rows = records(eeg.get("chanlocs"))
    if not rows:
        raise ValueError("SET has no channel locations; provide measured coordinates instead of a template")
    source_rows = lookup_rows(rows)
    if len(rows) != int(eeg.get("nbchan", -1)):
        raise ValueError("SET channel count and channel-location row count differ")
    selected = read_order(channels) if isinstance(channels, (str, Path)) else channels
    if selected is not None and (len(selected) != 28 or len({str(s).casefold() for s in selected}) != 28):
        raise ValueError("Exactly 28 unique signal channels must be selected")
    if relative:
        if montage_units is not None:
            raise ValueError("--relative and --montage-units are mutually exclusive; relative mode applies no physical scale")
        return extract_relative(set_path, out_path, eeg, chaninfo, rows, source_rows, selected, anchor, channels is not None)
    units, units_source, unit_fields, unknown_unit_fields = resolve_units(chaninfo, montage_units)
    frame = frame_metadata(chaninfo)
    # Validate real Cartesian fields before invoking MNE, which can create
    # fiducials for an incomplete montage. Such fiducials are never exported.
    for row in rows:
        label = row["labels"]
        if selected is None and channel_type(row) != "eeg":
            continue
        if selected is None or label.casefold() in {str(s).casefold() for s in selected}:
            location(row, label)
    trials = int(eeg.get("trials", 1))
    if trials < 1:
        raise ValueError("Invalid EEGLAB trial count")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            if trials == 1:
                inst = mne.io.read_raw_eeglab(set_path, preload=False, montage_units=units, verbose="ERROR")
                reader = "mne.io.read_raw_eeglab"
            else:
                inst = mne.read_epochs_eeglab(set_path, montage_units=units, verbose="ERROR")
                reader = "mne.read_epochs_eeglab"
        except Exception as error:
            raise ValueError(f"MNE could not read the supplied EEGLAB recording: {error}") from error
    captured = [str(item.message) for item in seen]
    # Radius is a plausibility diagnostic only: coordinate origin and individual
    # head size can differ. Never rescale or reject documented units from radius.
    available = dict(zip(inst.ch_names, inst.get_channel_types()))
    montage = inst.get_montage()
    close = getattr(inst, "close", None)
    if close:
        close()
    canonical = {name.casefold(): name for name, kind in available.items() if kind == "eeg"}
    if selected is None:
        selected = [name for name, kind in available.items() if kind == "eeg"]
    try:
        selected = [canonical[str(name).casefold()] for name in selected]
    except KeyError as error:
        raise ValueError(f"Selected channel is missing or is not an EEG signal: {error.args[0]}") from error
    if len(selected) != 28:
        raise ValueError(f"Expected 28 EEG signals, found {len(selected)}; use --channels to state the exact 28")
    if montage is None:
        raise ValueError("MNE found no montage; do not substitute standard/template coordinates")
    positions = montage.get_positions()
    if positions["coord_frame"] != "head":
        raise ValueError(f"Unexpected MNE coordinate frame: {positions['coord_frame']}")
    factor = UNIT_TO_METRES[units]
    exported = []
    for name in selected:
        raw = location(source_rows[name.casefold()], name)
        expected = raw[[1, 0, 2]] * np.array([-1, 1, 1]) * factor
        actual = np.asarray(positions["ch_pos"].get(name, np.full(3, np.nan)))
        if not np.isfinite(actual).all() or not np.allclose(actual, expected, rtol=0, atol=1e-12):
            raise ValueError(f"MNE position for {name} is missing or differs from the explicit EEGLAB coordinate transform")
        exported.append((name, *map(float, actual * 1000), "signal"))
    points = np.asarray([row[1:4] for row in exported], dtype=float)
    mean_radius = float(np.linalg.norm(points, axis=1).mean())
    plausibility = []
    if not 50 <= mean_radius <= 108.5:
        plausibility.append(
            f"Mean distance from the source origin is {mean_radius:.6g} mm, outside MNE's usual head-radius range. "
            "Check documented units and coordinate origin; positions were neither rescaled nor rejected by this heuristic."
        )
    if len(np.unique(points, axis=0)) != len(points) or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError("Channel positions are duplicate or geometrically degenerate")
    if not isinstance(anchor, str) or not anchor.strip():
        raise ValueError("--anchor must name an actual channel or supplied reference location")
    selected_by_key = {name.casefold(): name for name in selected}
    anchor_origin = "selected_recorded_signal"
    if anchor.casefold() in selected_by_key:
        anchor_name = selected_by_key[anchor.casefold()]
    else:
        reference_rows = lookup_rows(records(chaninfo.get("nodatchans")))
        reference = source_rows.get(anchor.casefold())
        anchor_origin = "recorded_channel_not_selected_as_signal"
        if reference is None:
            reference = reference_rows.get(anchor.casefold())
            anchor_origin = "EEG.chaninfo.nodatchans"
        if reference is None:
            raise ValueError(f"Anchor {anchor!r} has no actual location in the SET file; select an existing signal with --anchor, or supply a measured montage. No reference position will be invented.")
        anchor_name = reference["labels"]
        raw = location(reference, anchor_name)
        point = raw[[1, 0, 2]] * np.array([-1, 1, 1]) * factor * 1000
        if not 10 <= np.linalg.norm(point) <= 250:
            plausibility.append("Reference distance from the source origin is outside the usual head scale; verify the documented frame/units. No rescaling was applied.")
        if np.any(np.all(np.isclose(points, point, rtol=0, atol=1e-9), axis=1)):
            raise ValueError("Reference position duplicates a selected signal position")
        exported.append((anchor_name, *map(float, point), "reference"))
    metadata = {
        "schema": "rings-eeg-montage-v1", "source_file": set_path.name,
        "source_sha256": file_hash(set_path), "mne_version": mne.__version__, "reader": reader,
        "recording_kind": "continuous" if trials == 1 else "epoched", "trials": trials,
        "position_source": "imported EEGLAB Cartesian channel locations, read through MNE",
        "individual_digitization_verified": False,
        "position_provenance_note": "SET locations may be digitized or template-imported; this file alone does not establish individual measurement. No standard montage or inferred electrode positions were inserted.",
        "mne_generated_fiducials_exported": False,
        "source_units": units, "units_source": units_source, "explicit_unit_fields": unit_fields,
        "unrecognized_unit_fields": unknown_unit_fields, "mne_internal_units": "m", "output_units": "mm",
        "source_to_mne_axes": "[-Y, X, Z]", "source_to_mne_scale": factor,
        "mne_to_output_scale": 1000, "coordinate_frame": frame,
        "signal_count": 28, "channel_order": selected,
        "selection": "EEG file order" if channels is None else "explicit channel order",
        "anchor": anchor_name, "anchor_source": anchor_origin,
        "reference_coordinate_conversion": "If a reference row is present, it is the actual SET coordinate converted by the same explicit [-Y,X,Z] axis/unit rule; no reference electrode is inferred by MNE.",
        "anchor_note": "Geometric distance anchor only; no signal rereferencing is performed.",
        "reference_rows": len(exported)-28, "mean_signal_radius_mm": mean_radius,
        "scale_check_note": "Origin-dependent head radius is diagnostic only, not a scale inference or proof of declared units/digitization. Relative distances remain translation invariant.",
        "plausibility_warnings": plausibility,
        "warnings": captured,
    }
    return write_export(set_path, out_path, exported, metadata, ("x_mm", "y_mm", "z_mm"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", dest="set_path", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--channels", type=Path, help="Exactly 28 signal labels, one per line, in output order")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--montage-units", choices=tuple(UNIT_TO_METRES), help="Actual documented XYZ units; required for physical export if the header does not declare them")
    mode.add_argument("--relative", action="store_true", help="Keep common native Cartesian XYZ without guessing physical units; export x_native,y_native,z_native")
    parser.add_argument("--anchor", default="Cz", help="Actual signal or recorded reference coordinate used as geometric anchor")
    args = parser.parse_args()
    try:
        metadata = extract_montage(args.set_path, args.out, channels=args.channels,
                                   montage_units=args.montage_units, anchor=args.anchor, relative=args.relative)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Montage extraction failed: {error}\n")
    print(json.dumps({key: metadata[key] for key in ("signal_count", "anchor", "reference_rows", "source_units", "reader", "csv_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
