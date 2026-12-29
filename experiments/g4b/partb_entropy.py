"""Part B.1: cut entropies of trained Form-S, plus model-free recombination."""
from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np
import torch

torch.set_num_threads(4)

from kg_common import (  # noqa: E402
    Tee,
    dump_json,
    efficient_spectrum_at_cut_T4,
    load_npz,
    print_cuda_mem,
    seed_all,
)
from kg_models import KGFormS, normalize_rows  # noqa: E402


def load_forms_ckpt(path: str, device) -> KGFormS:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    a = payload["args"]
    model = KGFormS(
        payload["n_ent"],
        payload["n_rel"],
        payload["K"],
        int(a["d"]),
        int(a["dr"]),
        int(a["chi"]),
        int(a["q"]),
        int(a["m"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def recombination_frac(train_r: np.ndarray, test_r: np.ndarray, c: int, K: int) -> float:
    left_to_rights = defaultdict(set)
    right_to_lefts = defaultdict(set)
    for row in train_r:
        left = tuple(int(x) for x in row[1 : 1 + c])
        right = tuple(int(x) for x in row[1 + c : 1 + K])
        left_to_rights[left].add(right)
        right_to_lefts[right].add(left)
    n = test_r.shape[0]
    if n == 0:
        return float("nan")
    flag = 0
    for row in test_r:
        left = tuple(int(x) for x in row[1 : 1 + c])
        right = tuple(int(x) for x in row[1 + c : 1 + K])
        rights = left_to_rights.get(left, set())
        lefts = right_to_lefts.get(right, set())
        if any(rt != right for rt in rights) or any(lf != left for lf in lefts):
            flag += 1
    return flag / float(n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out_json", default="")
    p.add_argument("--log", default="")
    args = p.parse_args()
    log = args.log or os.path.join("logs", f"entropy_{args.dataset}.log")
    os.makedirs(os.path.dirname(log) or ".", exist_ok=True)
    seed_all(0)
    device = torch.device("cpu")
    with Tee(log):
        print(f"partb_entropy dataset={args.dataset} ckpt={args.ckpt}", flush=True)
        ds = load_npz(args.dataset)
        model, payload = load_forms_ckpt(args.ckpt, device)
        K = ds["K"]
        train, test = ds["train"], ds["test"]
        n_tr = ds["n_train_rel"]
        n_te = ds["n_test_rel"]
        with torch.no_grad():
            U = normalize_rows(model.U.detach().to(torch.float64))
            V = normalize_rows(model.V.detach().to(torch.float64))
            core = model.core.to(dtype=torch.float64)
            T4s = [t.detach().to(torch.float64) for t in core.get_T4_list()]
        rels = [int(r) for r in range(ds["n_rel"]) if n_tr[r] >= 30 and n_te[r] >= 10]
        if args.quick:
            rels = rels[:2]
        print(f"eligible relations: {len(rels)} K={K}", flush=True)
        rows = []
        for i, r in enumerate(rels):
            vr = V[r]
            rho0 = torch.outer(vr, vr)
            mask = train[:, 0] == r
            facts_r = train[mask]
            rhos_u = [rho0] + [None] * K
            rhos_w = [rho0]
            for k in range(K):
                ents = torch.as_tensor(facts_r[:, k + 1], dtype=torch.int64)
                u = U[ents]
                rho = (u.unsqueeze(-1) * u.unsqueeze(-2)).mean(dim=0)
                rho = 0.5 * (rho + rho.T)
                rhos_w.append(rho)
            test_r = test[test[:, 0] == r]
            for c in range(1, K):
                gram_cut = c + 1
                su = efficient_spectrum_at_cut_T4(T4s, gram_cut, rhos=rhos_u)
                sw = efficient_spectrum_at_cut_T4(T4s, gram_cut, rhos=rhos_w)
                rec = {
                    "dataset": args.dataset,
                    "rel": r,
                    "cut": c,
                    "n_train": int(n_tr[r]),
                    "n_test": int(n_te[r]),
                    "S_unw": float(su["S"]),
                    "S2_unw": float(su["renyi2"]),
                    "S_w": float(sw["S"]),
                    "S2_w": float(sw["renyi2"]),
                    "recomb": recombination_frac(facts_r, test_r, c, K),
                }
                rows.append(rec)
            print(
                f"  rel {r} ({i+1}/{len(rels)}) ntr={int(n_tr[r])} nte={int(n_te[r])} "
                f"S2w={[round(x['S2_w'], 4) for x in rows[-K+1:]]}",
                flush=True,
            )
        out = {"dataset": args.dataset, "ckpt": args.ckpt, "hparams": payload.get("args", {}), "rows": rows}
        path = args.out_json or os.path.join("results", f"entropy_{args.dataset}.json")
        dump_json(path, out)
        print(f"wrote {path} n_rows={len(rows)}", flush=True)
        print_cuda_mem()


if __name__ == "__main__":
    main()
