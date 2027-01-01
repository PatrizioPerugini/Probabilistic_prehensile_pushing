"""Are the twists in the planner's motion cones stable pushes? A test from the twist to the push wrench.

The gripper is at the centre of the object (x = z = 0) and the pusher is the first one, so neither the torque
arm nor the rotation of the pusher plays a role. For each twist: support friction from the ellipsoidal limit
surface, then the push wrench that closes the force balance, then the test whether two frictional contacts at
the corners of the pusher can give this wrench. Only the cones to be tested come from the planner's code.
"""
import argparse
import contextlib
import math
import os
import sys

import numpy as np
from scipy.optimize import nnls

MASS_G, MU_S, F_N, RE = 0.5 * 9.81, 0.8, 50.0, 0.006   # as in optimizer.py
MU_P, HALF_LEN, HALF_W = 0.8, 0.03, 0.03


def contact_rays():
    """Edges of the friction cones at the two pusher corners, as wrenches (fx, fz, torque about y)."""
    beta = math.atan(MU_P)
    rays = []
    for x in (-HALF_LEN, HALF_LEN):
        for side in (-1, 1):
            fx, fz = side * math.sin(beta), math.cos(beta)
            rays.append([fx, fz, -HALF_W * fx - x * fz])
    return np.array(rays)


def push_gap(twist, angle):
    """Angle in degrees between the push wrench that a twist needs and the friction cone of the pusher."""
    c, s = math.cos(angle), math.sin(angle)
    to_support = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    v = to_support @ np.asarray(twist, float)
    unit = np.array([v[0], v[1], RE**2 * v[2]]) / math.sqrt(v[0]**2 + v[1]**2 + (RE * v[2])**2)
    need = -MU_S * F_N * (to_support.T @ unit) - np.array([0, MASS_G, 0])
    scale = np.array([1, 1, 1 / HALF_LEN])
    rays = contact_rays() * scale
    need = need * scale
    _, rest = nnls((rays / np.linalg.norm(rays, axis=1, keepdims=True)).T, need / np.linalg.norm(need))
    return math.degrees(math.asin(min(1.0, rest)))


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--src", default="/opt/ppp")
    q.add_argument("--n", type=int, default=2000)
    a = q.parse_args()
    for d in ("MC_OPTIMIZATION", ""):
        sys.path.insert(0, os.path.join(a.src, d).rstrip("/"))
    from multipush_poc import MotionPlanner
    from utils.shapes import SShape
    opts = argparse.Namespace(time=0, position=0, lambda_entropy=.1, lambda_path=0, lambda_kl=0, discretization=0)
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        planner = MotionPlanner(N_steps=3, shape=SShape(), args=opts)
    rng = np.random.default_rng(0)
    straight = np.array([0, -1.0, 0])   # the gripper moves against the push direction, without rotation
    print("code in %s, %d random twists inside each cone" % (a.src, a.n))
    print("angle [deg]   stable pushes   median / largest gap of the others   edges of the cone: gap [deg]")
    for deg in (-10, -5, 0, 5, 10):
        hull, rays = planner.get_motionCones([0, 0, math.radians(deg)], 0)
        rays = rays[:4] / np.linalg.norm(rays[:4] * [1, 1, RE], axis=1, keepdims=True)
        gaps = np.array([push_gap(w @ rays, math.radians(deg)) for w in rng.dirichlet(np.ones(4), a.n)])
        bad = gaps[gaps > 1]
        print("%8d %13.1f %% %17s %32s" % (
            deg, 100 * np.mean(gaps <= 1), "%.1f / %.1f" % (np.median(bad), bad.max()) if len(bad) else "-",
            " ".join("%.1f" % push_gap(r, math.radians(deg)) for r in rays)))
        if deg == 0:
            inside = bool(np.all(hull.equations[:, :3] @ (1e-3 * straight) + hull.equations[:, 3] <= 1e-9))
            note = ("         straight push: needs a wrench inside the friction cone: %s, allowed by the planner: %s"
                    % (push_gap(straight, 0) < 1e-6, inside))
    print(note)


if __name__ == "__main__":
    main()
