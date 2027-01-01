"""Headless demo: plan a few problems with the authors' code and check the plans with our own code."""
import os
import subprocess
import sys
import tempfile

import check

HERE = os.path.dirname(os.path.abspath(__file__))
N = os.environ.get("DEMO_PROBLEMS", "4")


def drive(folder, name, *args):
    path = os.path.join(folder, name + ".jsonl")
    subprocess.run([sys.executable, os.path.join(HERE, "driver.py"), *args, "--out", path],
                   check=True, stdout=subprocess.DEVNULL)
    return path


def main():
    folder = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="ppp_")
    results = []

    def report(ok, text):
        results.append(ok)
        print("[demo] %s %s" % ("PASS" if ok else "FAIL", text), flush=True)

    gap, bad, angles = check.compare_cones(drive(folder, "cones", "cones"), "cos")
    report(gap < 1e-9 and bad == 0, "our cone code with the cosine of optimizer.py:113 equals the authors' cones "
           "(largest gap %.1e)" % gap)
    print("[demo] with the sine put right, %.0f %% of the authors' cone edges lie more than 1 degree outside the cone"
          % (100 * sum(a > 1 for a in angles) / len(angles)))
    print("[demo] planning %s square problems, pushers + velocity + position + time, README weights ..." % N, flush=True)
    r = check.summary(check.load(drive(folder, "nlp", "nlp", "--p", "1", "--t", "1", "--n", N)))
    print("[demo] median: %.1f s, %.3g mm, %.3g deg, goal distance %.2g, objective %.2g"
          % (r["time"], r["mm"], r["deg"], r["d"], r["obj"]))
    report(r["conv"] == r["n"], "SLSQP converged in %d of %d problems" % (r["conv"], r["n"]))
    report(r["end"] < 1e-9, "our integration of the twists gives the returned end pose (gap %.1e)" % r["end"])
    report(r["d"] <= 1e-5, "median goal distance <= 1e-5 (paper: 1e-6 to 1e-7)")
    report(r["onehot"] >= 95, "one pusher per step (p >= 0.99) in %.0f %% of the steps" % r["onehot"])
    report(r["in_cos"] >= 95, "twists inside the motion cone as shipped: %.0f %%" % r["in_cos"])
    report(r["in_sin"] >= 95, "twists inside the motion cone with the correct sine: %.0f %%" % r["in_sin"])
    good = all(results)
    print("[demo] RESULT: %s (%d/%d checks)" % ("PASS" if good else "FAIL", sum(results), len(results)))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
