"""Compare participant-level EEG2 response profiles in anatomical micrometers."""
import argparse
from contextlib import ExitStack
import csv
import gzip
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eeg"))
import group_response as gr


def anchors(path, ids):
    lookup = {int(root): i for i, root in enumerate(ids)}
    xyz = np.full((len(ids), 3), np.nan)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            i = lookup.get(int(row["root_id"]))
            if i is not None:
                if np.isfinite(xyz[i]).all():
                    raise ValueError("Duplicate coordinate ID")
                xyz[i] = [float(row[k]) for k in ("x_um", "y_um", "z_um")]
    if not np.isfinite(xyz).all():
        raise ValueError("Missing or invalid anatomical coordinates")
    return xyz


def correlation(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def distances(xyz, delta):
    left, right = xyz[delta > 0], xyz[delta < 0]
    if not len(left) or not len(right):
        return None, None
    return (float(np.mean(cKDTree(right).query(left)[0])),
            float(np.mean(cKDTree(left).query(right)[0])))


def report(args):
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        rows, _ = gr._manifest(csv.DictReader(f))
    ids, _, digest = gr._read_graph(args.graph)
    xyz = anchors(args.coordinates, ids)
    results = args.results.resolve(strict=True)
    first = json.loads(gr._safe_result(results, rows[0]["recording_id"], "run.json").read_text(encoding="utf-8"))
    channels = first["channel_names"]
    if len(channels) != 28 or len(set(channels)) != 28:
        raise ValueError("Expected 28 distinct channels")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp, ExitStack() as stack:
        stage = Path(tmp)/"report"
        stage.mkdir()
        records = []
        header = config = None
        for row in rows:
            rec, meta, header, config = gr._load_record(row, results, len(ids), digest, channels,
                                                         first["demo"], header, config)
            stack.callback(rec.close)
            records.append(rec)
        summary = stack.enter_context((stage/"channels.csv").open("w", newline="", encoding="utf-8"))
        nodes = stack.enter_context(gzip.open(stage/"nodes.csv.gz", "wt", newline="", encoding="utf-8"))
        sw, nw = csv.writer(summary), csv.writer(nodes)
        sw.writerow("split channel participants_A participants_B responsive_A responsive_B shared pearson_all_nodes pearson_responsive_union A_to_B_mean_um B_to_A_mean_um spatial_permutations_defined spatial_p_conditional_unadjusted".split())
        nw.writerow("split channel root_id x_um y_um z_um fraction_A fraction_B A_minus_B".split())
        for split in sorted({row["split"] for row in rows}):
            groups = [gr._group(records, split, g) for g in ("A","B")]
            na, nb = map(len, groups)
            people = list(groups[0].values()) + list(groups[1].values())
            for c, name in enumerate(channels):
                # Preserve the project's definition of a consistent participant response.
                flags = np.array([np.logical_and.reduce([s.flags[c] for s in sessions], axis=0)
                                  for sessions in people])
                used = flags.any(axis=0)
                flags = flags[:,used]
                a, b = flags[:na].sum(0), flags[na:].sum(0)
                delta = a * nb - b * na
                points = xyz[used]
                ab, ba = distances(points, delta)
                valid = close = 0
                if ab is not None:
                    rng = np.random.default_rng(args.seed)
                    total = a+b
                    for _ in range(args.permutations):
                        shuffled_a = flags[rng.permutation(na+nb)[:na]].sum(0)
                        u, v = distances(points, shuffled_a*(na+nb)-total*na)
                        if u is not None:
                            valid += 1
                            close += u+v <= ab+ba
                full_a, full_b = np.zeros(len(ids)), np.zeros(len(ids))
                full_a[used], full_b[used] = a/na, b/nb
                sw.writerow((split,name,na,nb,(a>0).sum(),(b>0).sum(),((a>0)&(b>0)).sum(),
                             correlation(full_a,full_b),correlation(a,b),ab,ba,valid,
                             (1+close)/(1+valid) if valid else None))
                for root, point, x, y in zip(ids[used], points, a/na, b/nb):
                    nw.writerow((split,name,root,*point,x,y,x-y))
        (stage/"analysis.json").write_text(json.dumps(dict(graph_sha256=digest,
            coordinates_sha256=gr._sha256(args.coordinates),demo=first["demo"],samples=header[2],
            config=first["config"], permutations=args.permutations,seed=args.seed,
            participant_rule="response in every supplied recording of this participant",
            distance="unweighted mean nearest-neighbour between opposite frequency differences; micrometers",
            permutation="exchange participant labels within split, fixed group sizes; conditional on both sets existing; exploratory unadjusted per channel",
            omitted_nodes="zero consistent responders in both groups"),indent=2),encoding="utf-8")
        stack.close()
        stage.rename(args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","results","graph","coordinates","out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--permutations", type=int, default=199)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.permutations < 0 or args.seed < 0:
        p.error("Expected nonnegative permutations and seed")
    report(args)
