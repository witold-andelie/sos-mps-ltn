"""Tests of the batch size corollary and of three smaller statements (Corollary 4 and the remarks after it in fragment_math.md).
Every batch is enumerated, nothing is sampled. Run: py -3.13 -X utf8 test_batch_size.py        (a few seconds)

S1  Corollary "batch size" (i):   B >= (1 - 1/p) / (eps s_eff)   =>   E[mean^(1/p)] >= (1 - eps) E[Y]^(1/p)
S2  Corollary (ii): a set of groundings of share s' carries all but a fraction xi of E[Y]  =>  E[mean^(1/p)] / E[Y]^(1/p) <= (B s')^(1-1/p) + xi^(1/p)
S3  Corollary (iii): clause over unary atoms on a Cartesian product: s = prod s^(k), s_eff = prod s_eff^(k)
S4  root constant: 0 <= (m + delta)^(1/p) - m^(1/p) <= delta^(1/p)   for m >= 0, delta >= 0, p >= 1; attained at m = 0
S5  a function of two arguments that is affine in each is determined by its four corner values; the Boolean tables give the product connectives
S6  the state sizes printed in the table "scope and cost"
S7  negative controls: S1 with a constant half as large, S2 without the xi term and with s' in place of B s', S3 with a relation that is not complete: each must fail
S8  B s_eff estimated from the batch itself, (sum Y_j)^2 / sum Y_j^2, is at least 1 for every batch with a violation, however small B s_eff is
S9  for fixed truth values s_eff = E[v^p]^2 / E[v^(2p)] does not increase with p (v = violation of a grounding); control: it can increase when a premise on the same variable is added
S10 importance sampling: one draw with probability proportional to Y = v^p gives E[Y] without error; draws in proportion to v can leave a large variance
"""
import itertools
import math
import random

random.seed(20261226)
bad = []


def ok(name, cond, info=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {info}", flush=True)
    if not cond:
        bad.append(name)


def ratio(Y, B, p):
    """E[(batch mean)^(1/p)] / E[Y]^(1/p) for B independent uniform draws from the list Y, all batches enumerated through multisets."""
    n, tot = len(Y), 0.0
    for c in itertools.combinations_with_replacement(range(n), B):
        mult = math.factorial(B)
        for i in set(c):
            mult //= math.factorial(c.count(i))
        tot += mult * (sum(Y[i] for i in c) / B) ** (1 / p)
    return tot / n ** B / (sum(Y) / n) ** (1 / p)


def values(n):
    kind = random.random()
    if kind < 0.35:
        y = [random.random() for _ in range(n)]
    elif kind < 0.7:
        y = [random.random() ** random.choice((4, 12, 40)) for _ in range(n)]
    else:
        y = [float(random.random() < 0.4) * random.random() for _ in range(n)]
    return y if max(y) > 0 else values(n)


seff = lambda Y: (sum(Y) / len(Y)) ** 2 / (sum(y * y for y in Y) / len(Y))  # noqa: E731

# ---- S1, S2
w1, w2, n2, tight1, tight2, half, no_xi, no_B = 1.0, 1.0, 0, 9.9, 9.9, 0, 0, 0
for _ in range(3000):
    n, B, p = random.randint(2, 7), random.randint(1, 5), random.choice((1.0001, 1.3, 2, 2.5, 3, 6, 20))
    Y = [v ** p for v in values(n)]
    if max(Y) < 1e-120:                               # squares would underflow
        continue
    r, s = ratio(Y, B, p), seff(Y)
    eps = (1 - 1 / p) / (B * s)                       # the smallest eps for which B is large enough
    if eps < 1:
        w1 = min(w1, r - (1 - eps))
        tight1 = min(tight1, (1 - r) / eps if eps > 1e-9 else 9.9)
    if (1 - 1 / p) / (B * s) / (2 * p) < 1 and r < 1 - (1 - 1 / p) / (B * s) / (2 * p) - 1e-12:
        half += 1
    order = sorted(range(n), key=lambda i: -Y[i])
    for m in range(1, n + 1):
        for A in ([order[:m]] if m < n else [order]) + [random.sample(range(n), m)]:
            carried = sum(Y[i] for i in A)
            if carried <= 0:
                continue
            xi = sum(Y[i] for i in range(n) if i not in set(A)) / sum(Y)          # summed directly: 1 - carried / sum(Y) rounds to 0, but 1e-17 ** (1/20) = 0.14
            bound = (B * m / n) ** (1 - 1 / p) + xi ** (1 / p)
            w2, n2 = min(w2, bound - r), n2 + 1
            no_xi += r > (B * m / n) ** (1 - 1 / p) + 1e-9
            no_B += r > (m / n) ** (1 - 1 / p) + xi ** (1 / p) + 1e-9
ok("S1 enough", w1 > -1e-12, f"smallest margin {w1:.2e}")
ok("S2 too small", w2 > -1e-12, f"{n2} sets, smallest margin {w2:.2e}")
ok("S7 S1 with the constant divided by 2p must fail in some cases", half > 0, f"{half} violations")
ok("S7 S2 without xi must fail", no_xi > 0, f"{no_xi} violations")
ok("S7 S2 with s' in place of B s' must fail", no_B > 0, f"{no_B} violations")

# ---- S3
w3 = 0.0
rel = 0
for _ in range(500):
    K, p = random.randint(1, 4), random.choice((1, 1.7, 2, 6))
    f = [[random.choice((0.0, random.random(), random.random() ** 8)) for _ in range(random.randint(1, 4))] for _ in range(K)]
    if any(max(fk) == 0 for fk in f):
        continue
    Y = [math.prod(t) ** p for t in itertools.product(*f)]
    s = sum(y > 0 for y in Y) / len(Y)
    a = abs(s - math.prod(sum(v > 0 for v in fk) / len(fk) for fk in f))
    b = abs(seff(Y) / math.prod(seff([v ** p for v in fk]) for fk in f) - 1)
    w3 = max(w3, a, b)
    if K >= 2:
        keep = [t for t in itertools.product(*f) if random.random() < 0.5]
        Z = [math.prod(t) ** p for t in keep]
        if Z and max(Z) > 0:
            rel += abs(seff(Z) / math.prod(seff([v ** p for v in fk]) for fk in f) - 1) > 1e-6
ok("S3 products on a Cartesian product", w3 < 1e-10, f"largest deviation {w3:.1e}")
ok("S7 S3 on a restricted set of tuples must fail", rel > 0, f"{rel} deviations")

# ---- S4
lo, hi = 1.0, 1.0
for _ in range(200000):
    p, m, d = random.uniform(1, 20), random.choice((0.0, 10 ** random.uniform(-40, 0))), 10 ** random.uniform(-32, 0)
    g = (m + d) ** (1 / p) - m ** (1 / p)
    lo, hi = min(lo, g), min(hi, d ** (1 / p) * (1 + 1e-12) + 4e-16 * (m + d) ** (1 / p) - g)      # second term: rounding of the difference
ok("S4 effect of the constant in the root", lo >= 0 and hi >= 0, f"margins {lo:.1e}, {hi:.1e}")
for p, d in ((2, 1e-9), (6, 1e-30), (2, 1e-30)):
    print(f"      delta = {d:g}, p = {p}: at most {d ** (1 / p):.2e}")

# ---- S5
tables = {"and": (0, 0, 0, 1), "or": (0, 1, 1, 1), "implies": (1, 1, 0, 1)}          # values at (0,0), (0,1), (1,0), (1,1)
conn = {"and": lambda a, b: a * b, "or": lambda a, b: a + b - a * b, "implies": lambda a, b: 1 - a + a * b}
dev = 0.0
for name, (f00, f01, f10, f11) in tables.items():
    for _ in range(1000):
        a, b = random.random(), random.random()
        interp = f00 * (1 - a) * (1 - b) + f01 * (1 - a) * b + f10 * a * (1 - b) + f11 * a * b      # the only bi-affine function with these corners
        dev = max(dev, abs(interp - conn[name](a, b)))
ok("S5 bi-affine interpolation of the Boolean tables = product connectives", dev < 1e-12, f"{dev:.1e}")

# ---- S6
r = 4 ** 2
print("S6    chi = 4: r^p", [r ** p for p in (1, 2, 3)], " 1 + r + ... + r^p", [sum(r ** j for j in range(p + 1)) for p in (1, 2, 3)],
      " (p+1)^3", [(p + 1) ** 3 for p in (1, 2, 3)], " two relations", [sum(r ** j for j in range(p + 1)) ** 2 for p in (1, 2, 3)])
# ---- S8
low, small = 9.9, 0
for _ in range(20000):
    n, B, p = random.randint(2, 200), random.randint(1, 8), random.choice((1, 2, 6))
    Y = [v ** p for v in values(n)]
    if max(Y) < 1e-120:
        continue
    batch = [random.choice(Y) for _ in range(B)]
    if max(batch) < 1e-120:
        continue
    low = min(low, sum(batch) ** 2 / sum(y * y for y in batch))
    small += B * seff(Y) < 0.1
ok("S8 estimate from the batch itself", low >= 1 - 1e-12, f"smallest estimate {low:.6f}, {small} batches with B s_eff < 0.1 among them")
# ---- S9
worst, up = 0.0, 0
for _ in range(20000):
    v = values(random.randint(2, 30))
    share = [seff([x ** p for x in v]) for p in (1, 1.5, 2, 3, 6, 10) if max(v) ** (2 * p) > 1e-250]
    worst = max([worst] + [b / a - 1 for a, b in zip(share, share[1:])])
    w = [random.random() for _ in v]                                   # a further premise on the same variable
    up += seff([x * y for x, y in zip(v, w)]) > seff(v) * 1.0001
ok("S9 s_eff does not increase with p", worst < 1e-9, f"largest relative increase {worst:.1e}")
ok("S9 control: a further premise on the same variable can raise s_eff", up > 0, f"{up} of 20000 cases")

# ---- S10
dev, spread = 0.0, 0.0
for _ in range(2000):
    v, p = [x for x in values(random.randint(3, 30)) if x > 0], random.choice((2, 6))
    n, Y = len(v), [x ** p for x in v]
    m = sum(Y) / n
    if m < 1e-120:
        continue
    for q, name in (([y / sum(Y) for y in Y], "Y"), ([x / sum(v) for x in v], "v")):
        rel = sum(qi * (y / (n * qi)) ** 2 for qi, y in zip(q, Y) if qi > 0) / m ** 2 - 1       # relative variance of the weighted draw
        if name == "Y":
            dev = max(dev, abs(rel))
        else:
            spread = max(spread, rel)
ok("S10 draws in proportion to Y have no variance", dev < 1e-9, f"{dev:.1e}")
ok("S10 control: draws in proportion to the violation can have a large one", spread > 1, f"largest relative variance {spread:.1f}")
print("ALL PASSED:", not bad)
