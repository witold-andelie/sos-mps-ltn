"""Coordinator check of results_test.json (written by p2_test.py): absolute errors, and whether every
case outside the 1e-10 relative threshold is a conditioning case (radicand near 0 or Z2 near 0).
Run after p2_test.py: py -3.13 -X utf8 verify_p2w.py
"""
import json
import math

d = json.load(open("results_test.json", encoding="utf-8"))
cases = d["cases"] if isinstance(d, dict) and "cases" in d else d
worst_abs_z2 = 0.0
unexplained = []
for c in cases:
    if c.get("forall2_undefined"):
        continue
    z2, z, n = c["Z2_rec"], c["Z_rec"], c["N_w"]
    abs_z2 = c["rel_err_Z2"] * abs(z2)
    worst_abs_z2 = max(worst_abs_z2, abs_z2)
    radicand = 1 - 2 * z / n + z2 / n
    ok_rel = c["rel_err_Z2"] < 1e-10 and c["rel_err_forall2"] < 1e-10
    # conditioning: d forall2 = d radicand / (2 sqrt(radicand)); with radicand ~ 1e-16 this is ~1e-8
    cond = radicand < 1e-12 or abs(z2) < 1e-6
    if not ok_rel and not cond:
        unexplained.append(c["name"])
    if not ok_rel:
        print(f"{c['name']}: N_w={n} radicand={radicand:.3e} rel_Z2={c['rel_err_Z2']:.2e} abs_Z2={abs_z2:.2e} "
              f"rel_f2={c['rel_err_forall2']:.2e}")
print(f"cases: {len(cases)}; worst absolute error of Z2: {worst_abs_z2:.3e}")
print("failures not explained by conditioning:", unexplained or "none")
grads = [c["rel_err_grad_Theta_max"] for c in cases if c.get("grad_tested")]
print(f"gradient cases: {len(grads)}; worst rel. error {max(grads):.2e}")
assert not unexplained
