"""Run the authors' planners on fixed problems and record everything as JSON lines.

The planner classes are used unchanged; only SciPy's minimize is wrapped to keep its result,
and the callback to time-stamp the iterates.
"""
import argparse
import contextlib
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np


def problems(n, seed):
    from utils.utils import random_points_test
    np.random.seed(seed)
    return random_points_test(num_points=n)


def make_shape(name):
    from utils.shapes import SShape, TShape
    return TShape(0.1, 0.1, 0.03, 0.02) if name == "T" else SShape()


def solve_nlp(job):
    a, i, start, goal = job
    import importlib
    name = "multipush_poc_pos" if a.p else "multipush_poc"
    mod = importlib.import_module(name)
    cls = mod.MotionPlannerPos if a.p else mod.MotionPlanner
    opts = argparse.Namespace(time=a.t, position=a.p, lambda_entropy=a.le, lambda_path=a.lp,
                              lambda_kl=a.lkl, discretization=0)
    kw = {}
    if a.pushers == 4:
        kw["wall_orientations"] = [0, -np.pi / 2, np.pi / 2, np.pi]
    rec = dict(i=i, start=list(start), goal=list(goal), shape=a.shape, p=a.p, t=a.t, le=a.le, lp=a.lp,
               lkl=a.lkl, mu=a.mu, pushers=a.pushers, src=a.src, load=os.getloadavg()[0])
    keep, trace = {}, []
    original = mod.minimize

    def wrapped(*args, **kwargs):
        keep["res"] = original(*args, **kwargs)
        return keep["res"]

    mod.minimize = wrapped
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        pl = cls(N_steps=a.steps, shape=make_shape(a.shape), args=opts, initial_state=start,
                 goal_state=goal, mu=a.mu, **kw)
        cb = pl.callback_func
        t0 = time.time()

        def callback(xk):
            trace.append([time.time() - t0, xk.tolist()])
            cb(xk)

        pl.callback_func = callback
        try:
            T, vels, states, of, iters, c = pl.optimize_motion_cone()
            rec.update(returned=T is not None, T=T, vels=vels, states=states, of=of, iters=iters,
                       c=None if c is None else list(c))
        except Exception as e:  # recorded: the authors' loop also catches everything
            rec.update(returned=False, error=repr(e))
        rec["time"] = time.time() - t0
        rec["obj_reached"] = pl.obj_reached
        if "res" in keep:
            r = keep["res"]
            rec.update(status=int(r.status), message=r.message, nit=int(r.nit), fun=float(r.fun), x=r.x.tolist(),
                       min_ineq=float(np.min(pl.ineq_constraints(r.x))),
                       max_eq=float(np.max(np.abs(pl.eq_constraints(r.x)))))
    mod.minimize = original
    rec["trace"] = trace
    return rec


def solve_rrt(job):
    a, i, start, goal = job
    from algorithms.rrt import RRT
    from model import Model
    model = Model(shape=make_shape(a.shape), goal_state=goal, eps_goal=a.eps, initial_state=start)
    pl = RRT(model, maximum_time=a.budget, step_size=a.step)
    np.random.seed(1000 + i)
    nodes, add = [], pl.add_node
    t0 = time.time()

    def add_node(state, *args, **kwargs):
        node = add(state, *args, **kwargs)
        nodes.append([time.time() - t0, np.asarray(state, float).tolist()])
        return node

    pl.add_node = add_node
    rec = dict(i=i, start=list(start), goal=list(goal), shape=a.shape, rrt=True, step=a.step, eps=a.eps,
               load=os.getloadavg()[0])
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        try:
            ok, _, _ = pl.plan(max_nodes=a.max_nodes)
            rec["reached"] = bool(ok)
        except Exception as e:
            rec["error"] = repr(e)
    rec.update(time=time.time() - t0, nodes=nodes)
    return rec


def dump_cones(a):
    """The authors' cone generators at random poses, to check our own cone code."""
    from multipush_poc import MotionPlanner
    from utils.utils import rotate_cone
    opts = argparse.Namespace(time=0, position=0, lambda_entropy=.1, lambda_path=0, lambda_kl=0, discretization=0)
    rng = np.random.default_rng(1)
    out = []
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        pl = MotionPlanner(N_steps=3, shape=make_shape("S"), args=opts, mu=a.mu)
        for _ in range(200):
            x = rng.uniform([-.045, -.04, -.25], [.03, .02, .25])
            for phi in (0, -np.pi / 2, np.pi / 2):
                _, v = pl.get_motionCones(x, phi)
                if v is not None:
                    v = rotate_cone(v, [0, 0, 1], phi)[:4].tolist()
                out.append(dict(x=x.tolist(), phi=phi, mu=a.mu, v=v))
    return out


def parse(argv=None):
    q = argparse.ArgumentParser()
    q.add_argument("mode", choices=["nlp", "rrt", "cones"])
    q.add_argument("--src", default="/opt/ppp")
    q.add_argument("--shape", default="S")
    for k in ("p", "t"):
        q.add_argument("--" + k, type=int, default=0)
    q.add_argument("--le", type=float, default=0.1)
    q.add_argument("--lp", type=float, default=0.0)
    q.add_argument("--lkl", type=float, default=0.0)
    q.add_argument("--mu", type=float, default=0.8)
    q.add_argument("--steps", type=int, default=3)
    q.add_argument("--pushers", type=int, default=3)
    q.add_argument("--n", type=int, default=20)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--procs", type=int, default=2)
    q.add_argument("--budget", type=float, default=160)
    q.add_argument("--eps", type=float, default=1e-4)
    q.add_argument("--step", type=float, default=0.01)
    q.add_argument("--max-nodes", type=int, default=1000000)
    q.add_argument("--out", required=True)
    return q.parse_args(argv)


def main():
    a = parse()
    for d in ("in_hand_manipulation", "MC_OPTIMIZATION", ""):
        sys.path.insert(0, os.path.join(a.src, d).rstrip("/"))
    if a.mode == "cones":
        rows = dump_cones(a)
        with open(a.out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        return
    starts, goals = problems(a.n, a.seed)
    jobs = [(a, i, s, g) for i, (s, g) in enumerate(zip(starts, goals))]
    with open(a.out, "w") as f, mp.Pool(a.procs) as pool:
        for r in pool.imap(solve_rrt if a.mode == "rrt" else solve_nlp, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(os.path.basename(a.out), r["i"], "%.1f s" % r["time"], r.get("status", r.get("reached")),
                  r.get("nit"), r.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
