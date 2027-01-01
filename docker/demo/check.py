"""Independent check of recorded plans. Uses no code of the authors.

Integrates the returned twists, measures the goal distance, and computes the motion cones from
the paper's Eqs. 3-5: force balance with the ellipsoidal limit surface, solved as a quadratic.
"""
import json
import math
import sys

import numpy as np
from scipy.optimize import nnls

MG, MUS, FN, RE = 0.5 * 9.81, 0.8, 50.0, 0.006
HALF_LEN, HALF_W = 0.03, 0.03
PHI = [0.0, -math.pi / 2, math.pi / 2, math.pi]


def generators(pose, phi, mu, kind):
    """Extreme twists of one pusher. kind: 'cos' as shipped, 'sin' corrected, 'adj' also with the SE(2) adjoint."""
    x, z, th = pose
    c, s = math.cos(th), math.sin(th)
    jt = np.array([[c, s, 0], [-s, c, 0], [x, z, 1.0]])
    js = jt.T
    if kind == "cos":
        jt = np.array([[c, c, 0], [-c, c, 0], [x, z, 1.0]])
    elif kind == "adj":
        jt = np.array([[c, s, 0], [-s, c, 0], [z * c + x * s, z * s - x * c, 1.0]])
        js = jt.T
    ell = np.diag([1, 1, 1 / RE**2])
    n = math.hypot(1, mu)
    rays = []
    for arm in (HALF_LEN, -HALF_LEN):
        for side in (1, -1):
            f = np.array([side * mu / n, 1 / n])
            w = np.array([f[0], f[1], -HALF_W * f[0] + arm * f[1]])
            p = np.linalg.solve(jt, -w / (MUS * FN))
            q = np.linalg.solve(jt, np.array([0, -MG / (MUS * FN), 0]))
            # |q + k p| = 1 on the ellipsoid, k > 0
            a, b, d = p @ ell @ p, 2 * p @ ell @ q, q @ ell @ q - 1
            disc = b * b - 4 * a * d
            if disc < 0:
                return None
            k = (-b + math.sqrt(disc)) / (2 * a)
            if k <= 0:
                return None
            rays.append(np.linalg.solve(js, ell @ (q + k * p)))
    cp, sp = math.cos(phi), math.sin(phi)
    rot = np.array([[cp, sp, 0], [-sp, cp, 0], [0, 0, 1]])  # the authors' sense of rotation
    return np.array(rays) @ rot.T


def angle_to_cone(v, rays):
    """Angle in degrees between a twist and the cone, with omega scaled by r*e."""
    scale = np.array([1, 1, RE])
    v = np.asarray(v, float) * scale
    if np.linalg.norm(v) < 1e-9:
        return 0.0
    v = v / np.linalg.norm(v)
    g = rays * scale
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    _, res = nnls(g.T, v)
    return math.degrees(math.asin(min(1.0, res)))


def dist(pose, goal):
    e = np.asarray(pose) - np.asarray(goal)
    return 0.9 * math.hypot(e[0], e[1]) + 0.1 * abs(e[2])


def decode(r, x):
    m, n = r["pushers"], 3
    n = (len(x) - 1) // (4 * m + (3 if r["p"] else 0))
    k = m * n
    v = np.array([x[1:k + 1], x[k + 1:2 * k + 1], x[2 * k + 1:3 * k + 1]]).T.reshape(n, m, 3)
    c = np.array(x[-k:]).reshape(n, m)
    return x[0], v, c


def rollout(r, x):
    """Execute the most probable pusher of each step (paper Eq. 10)."""
    T, v, c = decode(r, x)
    best = c.argmax(axis=1)
    pose, path = np.array(r["start"]), []
    for i, j in enumerate(best):
        path.append((pose.copy(), int(j), v[i, j]))
        pose = pose + v[i, j] * T / (len(best) - 1)
    return pose, path, c


def analyse(r):
    out = dict(i=r["i"], ok=bool(r["returned"]), time=r["time"], nit=r.get("nit"), status=r.get("status"),
               obj=r.get("of"), d=math.inf, d20=math.inf)
    if r["trace"]:
        early = [x for t, x in r["trace"] if t <= 20]
        if early:
            out["d20"] = dist(rollout(r, early[-1])[0], r["goal"])
    if not r["returned"]:
        out["d20"] = math.inf if r["time"] <= 20 else out["d20"]
        return out
    pose, path, c = rollout(r, r["x"])
    e = pose - np.array(r["goal"])
    out.update(d=dist(pose, r["goal"]), mm=1000 * math.hypot(e[0], e[1]), deg=math.degrees(abs(e[2])),
               same_end=float(np.abs(pose - np.array(r["states"][-1])).max()), pmax=c.max(axis=1).tolist(),
               seq=[j for _, j, _ in path], min_ineq=r["min_ineq"])
    out["switches"] = sum(a != b for a, b in zip(out["seq"], out["seq"][1:]))
    if r["time"] <= 20:
        out["d20"] = out["d"]
    for kind in ("cos", "sin", "adj"):
        ang = []
        for p, j, v in path:
            g = generators(p, PHI[j], r["mu"], kind)
            ang.append(180.0 if g is None else angle_to_cone(v, g))
        out["ang_" + kind] = ang
    return out


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def rrt_at(r, t):
    return min((dist(s, r["goal"]) for when, s in r["nodes"] if when <= t), default=dist(r["start"], r["goal"]))


def summary(rows):
    a = [analyse(r) for r in rows]
    ok = [x for x in a if x["ok"]]

    def med(key, src):
        return float(np.median([x[key] for x in src])) if src else math.nan

    def share(vals, test):
        vals = [v for x in ok for v in x[vals]]
        return 100 * float(np.mean([test(v) for v in vals])) if vals else math.nan

    return dict(n=len(a), plans=len(ok), conv=sum(x["status"] == 0 for x in a), time=med("time", a), nit=med("nit", ok),
                d=med("d", a), d20=med("d20", a), mm=med("mm", ok), deg=med("deg", ok), obj=med("obj", ok),
                infeas=sum(x["min_ineq"] < -1e-6 for x in ok),
                onehot=share("pmax", lambda p: p >= .99), in_cos=share("ang_cos", lambda v: v <= 1),
                in_sin=share("ang_sin", lambda v: v <= 1), in_adj=share("ang_adj", lambda v: v <= 1),
                sw=sum(x["switches"] for x in ok), end=max((x["same_end"] for x in ok), default=math.nan))


def compare_cones(path, kind):
    """Largest relative difference with the authors' generators; angle between 'cos' and 'sin' cones."""
    worst, bad, angles = 0.0, 0, []
    for r in load(path):
        g = generators(r["x"], r["phi"], r["mu"], kind)
        if (g is None) != (r["v"] is None):
            bad += 1
            continue
        if g is None:
            continue
        v = np.array(r["v"])
        # same set of rays, any order
        gap = max(min(np.linalg.norm((a - b) * [1, 1, RE]) for b in v) for a in g)
        worst = max(worst, gap)
        h = generators(r["x"], r["phi"], r["mu"], "sin")
        if h is not None:
            angles += [angle_to_cone(a, h) for a in v]
    return worst, bad, angles


if __name__ == "__main__":
    head = None
    for name in sys.argv[1:]:
        res = summary(load(name))
        if head is None:
            head = list(res)
            print("file", *head, sep="\t")
        print(name.split("/")[-1][:-6], *["%.3g" % res[k] for k in head], sep="\t")
