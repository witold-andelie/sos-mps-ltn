"""Part B.3-4: Spearman correlations of cut entropy vs split loss."""
from __future__ import annotations

import argparse
import json
import os

from kg_common import Tee, dump_json, print_cuda_mem, spearman_with_p


def loadj(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entropy_json", nargs="+", required=True)
    p.add_argument("--split_json", nargs="+", required=True)
    p.add_argument("--full_json", nargs="+", required=True)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out_json", default="results/partb_corr.json")
    p.add_argument("--log", default="logs/partb_corr.log")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    with Tee(args.log):
        ent_rows = []
        for path in args.entropy_json:
            ent_rows.extend(loadj(path)["rows"])
        full_mrr = {}
        for path in args.full_json:
            obj = loadj(path)
            ds = obj["dataset"]
            full_mrr[ds] = {
                "overall": obj.get("test", {}),
                "per_rel": {int(k): v for k, v in obj.get("test_per_rel", {}).items()},
            }
        split_mrr = {}
        split_overall = []
        for path in args.split_json:
            obj = loadj(path)
            ds = obj["dataset"]
            cut = int(obj["hparams"]["split_cut"])
            split_mrr[(ds, cut)] = {int(k): v for k, v in obj.get("test_per_rel", {}).items()}
            split_overall.append(
                {
                    "dataset": ds,
                    "cut": cut,
                    "test": obj.get("test", {}),
                    "n_params": obj.get("n_params"),
                    "train_seconds": obj.get("train_seconds"),
                    "ckpt": obj.get("ckpt"),
                }
            )
        points = []
        for rec in ent_rows:
            ds, r, c = rec["dataset"], int(rec["rel"]), int(rec["cut"])
            if ds not in full_mrr:
                continue
            if (ds, c) not in split_mrr:
                continue
            fr = full_mrr[ds]["per_rel"].get(r)
            sr = split_mrr[(ds, c)].get(r)
            if fr is None or sr is None:
                continue
            mrr_f = float(fr["mrr"])
            mrr_s = float(sr["mrr"])
            if mrr_f <= 1e-12:
                continue
            loss = (mrr_f - mrr_s) / mrr_f
            points.append(
                {
                    "dataset": ds,
                    "rel": r,
                    "cut": c,
                    "S2_w": rec["S2_w"],
                    "S2_unw": rec["S2_unw"],
                    "S_w": rec["S_w"],
                    "S_unw": rec["S_unw"],
                    "recomb": rec["recomb"],
                    "mrr_full": mrr_f,
                    "mrr_split": mrr_s,
                    "loss": loss,
                    "n_test": rec["n_test"],
                    "n_train": rec["n_train"],
                }
            )
        print(f"n_points={len(points)}", flush=True)

        def corr_block(pts, key):
            x = [p[key] for p in pts]
            y = [p["loss"] for p in pts]
            r, pv, n = spearman_with_p(x, y)
            return {"r": r, "p": pv, "n": n, "key": key}

        pooled = {
            "S2_w": corr_block(points, "S2_w"),
            "S2_unw": corr_block(points, "S2_unw"),
            "recomb": corr_block(points, "recomb"),
        }
        print("pooled", pooled, flush=True)
        per_ds = {}
        datasets = sorted(set(p["dataset"] for p in points))
        for ds in datasets:
            pts = [p for p in points if p["dataset"] == ds]
            per_ds[ds] = {
                "S2_w": corr_block(pts, "S2_w"),
                "S2_unw": corr_block(pts, "S2_unw"),
                "recomb": corr_block(pts, "recomb"),
            }
            print(f"dataset {ds} n={len(pts)}", per_ds[ds], flush=True)
        by_s2 = sorted(points, key=lambda p: p["S2_w"])
        low10 = by_s2[:10]
        high10 = list(reversed(by_s2[-10:]))
        print("LOW10 S2_w", flush=True)
        for p in low10:
            print(
                f"  {p['dataset']} rel={p['rel']} cut={p['cut']} S2w={p['S2_w']:.4f} "
                f"loss={p['loss']:.4f} mrrF={p['mrr_full']:.4f} mrrS={p['mrr_split']:.4f}",
                flush=True,
            )
        print("HIGH10 S2_w", flush=True)
        for p in high10:
            print(
                f"  {p['dataset']} rel={p['rel']} cut={p['cut']} S2w={p['S2_w']:.4f} "
                f"loss={p['loss']:.4f} mrrF={p['mrr_full']:.4f} mrrS={p['mrr_split']:.4f}",
                flush=True,
            )
        out = {
            "n_points": len(points),
            "pooled": pooled,
            "per_dataset": per_ds,
            "low10": low10,
            "high10": high10,
            "split_overall": split_overall,
            "points": points,
        }
        dump_json(args.out_json, out)
        print(f"wrote {args.out_json}", flush=True)
        print_cuda_mem()


if __name__ == "__main__":
    main()
