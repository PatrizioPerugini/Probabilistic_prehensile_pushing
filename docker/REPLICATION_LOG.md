---
venue: RAL
year: 2025
repo: PatrizioPerugini__Probabilistic_prehensile_pushing
url: https://github.com/PatrizioPerugini/Probabilistic_prehensile_pushing
commit: 1d5d96a
paper: "Pushing Everything Everywhere All At Once: Probabilistic Prehensile Pushing"
languages: Python
ros: none
upstream_docker: none
replication_files: docker/Dockerfile, docker/requirements.txt, docker/demo/run_demo.py, docker/demo/driver.py, docker/demo/check.py, docker/demo/cone_test.py, docker/demo/gurobipy_standin.py
base_image: python:3.10.13-slim-bookworm
gpu_required: "no"
data: none (random problems from the authors' sampler, seed 0)
demo: "authors' planner on 4 square problems, plans checked by an independent integration and independent motion cones"
run_command: "docker build -f docker/Dockerfile -t prehensile-pushing-demo . && docker run --init --rm --cpus=2 --memory=6g prehensile-pushing-demo"
result: partial
result_detail: "Planner runs and returns a plan for 157 of 160 problems with the README weights, but no claim holds in full and one holds in part: median goal distance 6e-4 to 3e-2 (paper 1e-6 to 1e-7), 69 % of the executed twists inside the correct motion cone (cosine in place of a sine), KL term with inverted sign adds pusher switches; L shape, MuJoCo and robot: no code in this repository"
fixes: "versions chosen by us (no requirements.txt; SciPy 1.9.1 from the paper); empty stand-in for gurobipy; in a separate copy only: optimizer.py:113 cos to sin, main_nlp.py:102-122 dedented"
image_size: 657 MB
build_minutes: 2
work_minutes: 272
date: "2026-12-31"
---

## Summary

The planner installs and runs, and usually converges with the README weights. Its results are far from the paper's: 33 of 160 problems (9 of 20 in the best cell) reach a goal distance of 1e-5, and the median objectives are thousands of times larger than in Table I, or more. The motion cones contain a cosine where a sine belongs, so about 3 in 10 executed twists are not stable pushes. With the weights stated in the paper, SLSQP nearly always fails, and the script still counts the runs as successes.

Of nine claims fixed before the first run, one (C9, convergence) holds with the README weights only, and eight fail.

## Repository

- `MC_OPTIMIZATION/`: the optimiser, with (`-p 1`) and without (`-p 0`) position variables. `in_hand_manipulation/`: RRT-MC. `utils/`: cones, shapes, sampler.
- Square and T shapes only. No L shape, MuJoCo or robot code, results or tests (the authors' simulator is a separate repository, see "Test of this branch"). The README names a `requirements.txt` that does not exist.
- Defaults against the paper: 3 pushers (paper 4), path and KL weights 0 (paper 0.1). N = 3 in both.

## Steps

1. Wrote the criterion before the build. A time-stamped amendment after a two-problem smoke test adds informative runs; it changes no claim or threshold.
2. Image with SciPy 1.9.1. The first build failed on a wrong line range in our own fix of the second copy. gurobipy was not installed (licence): `utils/fast_mc.py` imports it, but only `MotionConeG` uses it and nothing calls that class. The image holds an empty module that raises when used.
3. `driver.py` calls the authors' planner classes unchanged and records SLSQP's own status. `check.py` uses none of their code: it integrates the returned twists and computes the cones from Eqs. 3-5. With the cosine left in, our cones equal theirs to 2.4e-14 on 200 poses, three pushers each, and with the sine to 1.0e-13.
4. Ran 20 problems (seed 0) per setting: Table I with README weights (entropy 0.1, path 0, KL 0) and with the paper's (all 0.1), RRT-MC, Fig. 6, and four variants of ours. About 4 h 15 min, 2 CPUs, one container at a time, load 2-4.

## Result

Medians over 20 problems, README weights. `d` = 0.9 position [m] + 0.1 angle [rad], as in the paper.

| Shape, variables | Time s, paper / ours | Paper objective | Our objective | Our d | Position mm | Converged | Twists in correct cone |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Square ξ,p | 23 / 36.1 | e-6 | 2.4e-2 | 3.0e-2 | 21.3 | 19/20 | 58 % |
| Square ξ,p,T | 20 / 41.5 | e-6 | 1.0e-2 | 1.0e-2 | 6.0 | 18/20 | 62 % |
| Square ξ,p,P | 34 / 26.9 | e-7 | 1.4e-2 | 1.6e-2 | 12.5 | 20/20 | 68 % |
| Square ξ,p,P,T | 31 / 53.1 | e-7 | 5.3e-4 | 5.9e-4 | 0.17 | 18/20 | 72 % |
| T ξ,p | 27 / 33.8 | e-6 | 1.7e-2 | 2.0e-2 | 12.0 | 19/20 | 67 % |
| T ξ,p,T | 23 / 32.7 | e-6 | 4.0e-3 | 4.5e-3 | 4.8 | 18/20 | 70 % |
| T ξ,p,P | 39 / 23.1 | e-6 | 1.4e-2 | 1.7e-2 | 12.2 | 19/20 | 84 % |
| T ξ,p,P,T | 37 / 50.0 | e-7 | 6.4e-3 | 7.1e-3 | 4.7 | 19/20 | 70 % |

Position and objective are medians over the returned plans; `d` counts a missing plan as infinite. Our CPU is not the paper's.

| Criterion | Observed | |
| --- | --- | --- |
| C1 RRT-MC / ours at 20 s: >= 1000 (square), >= 100 (T) | 2.0 and 2.0 (paper's weights: 1.1 and 0.7) | FAILS |
| C2 RRT-MC at 140 / 160 s against ours at 20 s: >= 10 | 0.5 and 0.4 | FAILS |
| C3 times within a factor 2 of Table I | 7 of 8 cells (square ξ,p,T: 2.08); paper's weights 1 of 8 | FAILS |
| C4 adding T saves time in 4 pairs | 1 of 4 with either set of weights | FAILS |
| C5 adding P lowers d by >= 5 in 4 pairs | 1.9, 17, 1.2, 0.6; paper's weights 1.2, 0.6, 1.3, 0.4 | FAILS |
| C6 median d <= 1e-5 | 0 of 8 cells; 33 of 160 single problems | FAILS |
| C7 one pusher per step; twists in cone >= 95 % | one-hot 97 % overall (91.7 to 100 % per cell); in the correct cone 69 % | FAILS |
| C8 KL penalty reduces switches by 15 % at mu 0.4, 0 at 1.0 | 19 to 30 switches (Q = -58 %); 11 to 38 (Q = -245 %) | FAILS |
| C9 SLSQP converges in >= 90 % | README weights 150/160, every cell >= 18/20; paper's weights 13/160 | PARTLY |

**Fig. 5.** RRT-MC (step 0.01, eps 1e-4, 160 s): median d = 0.045, 0.027, 0.018, 0.011, 0.010 at 20, 40, 87, 140, 160 s for the square; 0.044, 0.025, 0.015, 0.010, 0.010 for the T. It reaches eps in 2 and 3 of 20. The paper's curve reaches 0.01 to 0.1 mm. If our method is allowed to finish, its d is 16 times (square) and 1.4 times (T) smaller than RRT-MC's at 160 s.

**The paper's weights (all 0.1).** 150 of 160 runs return a plan and the script would call them successes, but SLSQP converged in 13, 133 of the 150 plans violate the constraints by more than 1e-6, and no problem reaches d = 1e-5. The code subtracts the path and KL terms, so it rewards long paths and changes of pusher.

**Variants of ours** (informative, README weights, ξ,p,P,T unless stated):

| Variant | Square d | T d | Remark |
| --- | --- | --- | --- |
| Correct sine | 5.4e-3 | 6.8e-3 | 100 % and 98 % of the twists in the correct cone, so valid plans are found |
| Path and KL signs as in Eq. 14 (weights -0.1) | 3.5e-2 | 4.1e-2 | 12 and 11 plans of 20; no switches at all |
| Fourth pusher at 180 degrees | 1.8e-3 | 1.7e-6 | 10 and 11 of 20 reach 1e-5; 70 and 80 s |
| mu = 1.0 | 8.6e-7 | - | the paper's order of magnitude |

**Fig. 6 with path weight 0.** Total switches without / with KL as shipped: 21 / 35 (mu 0.4), 7 / 37 (0.8), 8 / 38 (1.0). With the sign of Eq. 14 they fall, on the problems solved in both cases: 15 to 3 (13 problems), 5 to 3 (12), 4 to 2 (17), but 3 to 8 of 20 problems get no plan. So the idea works in direction once the sign is put right; the paper's curve is not reproduced.

Demo output (2 min 22 s):

```
[demo] PASS our cone code with the cosine of optimizer.py:113 equals the authors' cones (largest gap 2.4e-14)
[demo] with the sine put right, 61 % of the authors' cone edges lie more than 1 degree outside the cone
[demo] planning 4 square problems, pushers + velocity + position + time, README weights ...
[demo] median: 56.0 s, 2.5 mm, 0.199 deg, goal distance 0.0038, objective 0.0035
[demo] PASS SLSQP converged in 4 of 4 problems
[demo] PASS our integration of the twists gives the returned end pose (gap 0.0e+00)
[demo] FAIL median goal distance <= 1e-5 (paper: 1e-6 to 1e-7)
[demo] PASS one pusher per step (p >= 0.99) in 100 % of the steps
[demo] PASS twists inside the motion cone as shipped: 100 %
[demo] FAIL twists inside the motion cone with the correct sine: 58 %
[demo] RESULT: FAIL (5/7 checks)
```

## Defects

Seen in a run:

- `MC_OPTIMIZATION/optimizer.py:113`: `s = math.cos(x[2])`; `compute_rigid_transform` (line 96) uses the sine. It affects every pose, including angle 0, where s becomes 1. 61 % of the cone edges at random poses lie more than 1 degree outside the correct cone (median 1.7, largest 90 degrees). Of 157 plans, 59 have all their twists in the correct cone.
- `multipush_poc_pos.py:94` and `:141`: the position variables are overwritten by the integrated positions. In the `-p 1` runs they moved by at most 1.4e-11 from the initial guess. So the "ξ,p,P" variants are the same single-shooting problem from another initial guess, not direct transcription.
- `multipush_poc_pos.py:106`, `multipush_poc.py:101`: the KL and path terms are subtracted, against Eq. 14. The KL direction is also reversed (`optimizer.py:172-184`).
- `multipush_poc*.py:222` and `:295-296`: a plan is accepted once the objective has been below 0.1, whatever SLSQP says. One command-line run counted as a success stopped after 9 iterations with mean objective 0.33 and pusher probabilities 0.30, 0.41, 0.30.
- `main_nlp.py:102-122`: the planner call sits inside the `else`, so the README command for "pushers, velocity and time" (`-nlp 1 -t 1`) plans nothing, reports 0 successes and 0 failures and prints an average of `nan`. Dedenting the block fixes it.
- `main.py:29` with `-nlp` defaulting to 1: the README command for RRT runs the NLP. `-nlp 0` is needed.
- `main_rrt.py:45`: the start pose is not passed to the model; RRT-MC always starts from (-0.01, -0.01, 0). Our comparison passes it.
- `main_rrt.py:50`: planning stops at 30 nodes. In our runs without that limit, node 30 came after about 113 s, so the shipped limit would end a 140-160 s budget early.

Found by reading only:

- `optimizer.py:94-100`: the transpose of the homogeneous transform takes the place of the SE(2) adjoint of Eq. 4, so the torque arm is (x, z) and not a cross product. With our derivation of the adjoint, 35 to 53 % of the twists would be in the cone. This rests on our reading of the frames.
- `multipush_poc*.py:296-305` with `main_nlp.py:78-85`: when the planner gives up it returns None, which is counted as a success and should then break `np.mean`.
- `rrt.py:72-79`: the pusher index is 0 whenever a sample is directly reachable, whichever pusher reaches it.
- RRT-MC uses friction 0.9 and a pusher 0.1 m wide; the optimiser 0.8 and 0.06 m, for both shapes.
- The README lists `-gp` and `-sp`; `main.py` has neither.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/PatrizioPerugini__Probabilistic_prehensile_pushing.git
cd PatrizioPerugini__Probabilistic_prehensile_pushing
docker build -f docker/Dockerfile.demo -t osrr/patrizioperugini__probabilistic_prehensile_pushing:demo .
docker run --init --rm --cpus=2 --memory=6g osrr/patrizioperugini__probabilistic_prehensile_pushing:demo
```

The demo exits with code 1 when a check fails. One cell of the table (`<out>` must be writable by uid 1000):

```
docker run --init --rm -v <out>:/out osrr/patrizioperugini__probabilistic_prehensile_pushing:demo sh -c \
  "python /opt/demo/driver.py nlp --shape S --p 1 --t 1 --out /out/a.jsonl && python /opt/demo/check.py /out/a.jsonl"
```

Other options: `--lp --lkl --mu --pushers 4 --src /opt/ppp_fix`, and mode `rrt`.

## Limitations / notes

- Not run: L shape and real robot (no code), MuJoCo simulation (separate repository).
- The paper fixes the goal per shape without giving it; the authors' sampler varies it. The place of the fourth pusher is not given either. Both could explain part of the gap in goal distance.
- Friction in Fig. 6 is the pusher friction `mu` of the planner's constructor (no command-line option); the gripper friction stayed at 0.8.
- The RRT-MC step size behind Fig. 5 is not stated. We used the README's 0.01 and tried no other.
- Library versions other than SciPy are our choice. Timings were taken beside another job.

## Reviewer note (2026-12-31)

- Recomputed all 16 Table I cells and 11 of the other settings from the raw solver vectors with a separate script. Times, goal distances, objectives, convergence (150/160 and 13/160), 33 of 160 problems at 1e-5 and 133 infeasible plans agree with the text.
- Tested the cones the other way round, from the twist to the push wrench it needs, with the exact ellipsoid instead of the hull of four rays. With the README weights 97 to 100 % of the twists per cell pass with the shipped cosine and 47 to 86 % with the sine (hull test above: 58 to 84 %). In the corrected copy 98 to 100 % pass. The conclusion does not depend on the test.
- The cosine, the overwritten position variables, the subtracted path and KL terms, the acceptance rule, the planner inside the `else` and the missing start pose were confirmed in the source.

## Test of this branch (2027-01-01)

Built and run on a second computer (3 CPUs, 12 GB of memory, one thread for each problem). The Docker files of the branch differ from the ones above in the name `docker/Dockerfile`, the file `docker/requirements.txt` (same versions) and the new `docker/demo/cone_test.py`. All numbers below were recomputed from the raw solver vectors with a separate script, which gives the solver's objective value to 1e-16 in the runs with the README weights.

**Table I, README weights**, the same 160 problems, as released and in the copy with the sine (`/opt/ppp_fix`). Median goal distance over 20 problems; a missing plan counts as infinite.

| Shape, variables | Time s, released | d, released | d, with the sine | d <= 1e-5, released / sine | Converged, released / sine |
| --- | --- | --- | --- | --- | --- |
| Square ξ,p | 27 | 1.6e-2 | 2.8e-2 | 2 / 0 | 18 / 15 |
| Square ξ,p,T | 28 | 6.8e-3 | 1.3e-2 | 5 / 0 | 17 / 19 |
| Square ξ,p,P | 15 | 1.7e-2 | 9.6e-3 | 5 / 0 | 20 / 19 |
| Square ξ,p,P,T | 28 | 1.4e-3 | 2.4e-3 | 10 / 6 | 19 / 20 |
| T ξ,p | 18 | 3.5e-2 | 2.5e-2 | 1 / 0 | 17 / 18 |
| T ξ,p,T | 23 | 7.0e-3 | 8.6e-3 | 8 / 0 | 19 / 19 |
| T ξ,p,P | 14 | 1.5e-2 | 9.7e-3 | 3 / 0 | 20 / 20 |
| T ξ,p,P,T | 29 | 3.4e-3 | 7.9e-3 | 9 / 1 | 19 / 19 |

- Released: 149 of 160 converge, 156 return a plan, 43 reach 1e-5. First computer: 150, 157 and 33. The problems and versions are the same, so the path of SLSQP depends on the computer, and single medians change by up to a factor of about 2.5.
- With the sine: 149 converge, 155 return a plan, and only 7 reach 1e-5. The medians are not better in general.
- Executed twists that are stable pushes (test from the twist to the push wrench, 1 degree, torque arm as in the code): 65 % as released, 97 % with the sine.
- In the `-p 1` runs the nine position variables did not move at all from the (clipped) initial guess.

**Cone test** (`cone_test.py`; gripper at the object centre, first pusher): at gripper angles of -10, -5, 0, 5 and 10 degrees, 12, 18, 26, 34 and 41 % of random twists inside the released cones are stable pushes, and 100 % with the sine. At angle 0 the straight push, which needs a wrench inside the friction cone, is 12.8 degrees outside the released cone. The RRT-MC baseline (`in_hand_manipulation/model.py:93`) uses the transposed transform with the sine.

**Total time T = 2** (informative). Sec. V of the paper gives T = 2; `optimizer.py:50` has `self.T_ig = 0.15`. With 2.0 there, released cones, README weights:

| `-p 1`, 20 problems each | d, T = 0.15 | d, T = 2 | d <= 1e-5 | Converged |
| --- | --- | --- | --- | --- |
| Square ξ,p,P | 1.7e-2 | 5.1e-7 | 5 -> 12 | 20 -> 17 |
| Square ξ,p,P,T | 1.4e-3 | 8.5e-5 | 10 -> 9 | 19 -> 15 |
| T ξ,p,P | 1.5e-2 | 1.8e-2 | 3 -> 8 | 20 -> 13 |
| T ξ,p,P,T | 3.4e-3 | 8.4e-6 | 9 -> 10 | 19 -> 13 |

So the paper's order of magnitude appears in one cell and nearly in another. It does not survive the sine: with both changes, square and T ξ,p,P reach 1e-5 in 1 and 2 of 20 (medians 3.8e-2 and 4.3e-2). In `-p 0` the initial guess uses its own time of 0.1 s (`multipush_poc.py:243`), so this one change is not a fair test there: square ξ,p got worse (median 0.16), and with `-t 1` nothing changes.

**Other settings** (informative):

- All weights 0.1, 18 problems (6 square ξ,p; 6 square and 6 T ξ,p,P,T): 1 converged, 18 returned a plan. From the command line, 3 of 3 such runs were counted as successes, although SLSQP stopped with exit modes 8, 4 and 4.
- Two one-line changes in `multipush_poc*.py` (accept only `result.success`; raise an exception in place of returning None) make the script count these 3 runs as failures. With a planner that gives up once in three problems, the released script counts 3 successes and then stops with a TypeError in `np.mean`; with the exception it counts 2 and 1.
- README command `-nlp 1 -t 1`: 0 runs and `nan` as released; 2 of 2 problems planned after dedenting lines 102-122 (mean objective 1.2e-6).
- Objective of the released class on hand-made vectors, path weight 0.1: direct path -0.0030, detour -0.0073; KL weight 0.1: same pusher 0, changing pusher -0.89; entropy weight 0.1: one pusher 0.034, uniform 0.330. The solver minimises, so it prefers the detour and the change of pusher. The entropy term has the useful sign in the code; as printed in Eq. 14 (plus p log p) it would favour the uniform distribution.
- Torque arm: with the sine and our cross product (z cos + x sin, z sin - x cos) in place of (x, z), 20 square problems ξ,p,P,T: median d 1.4e-2, 19 converged, 1 reaches 1e-5. This rests on our reading of the frames.
- Sine, T = 2 and a fourth pusher at 180 degrees, square ξ,p,P,T: median d 5.4e-2, 13 of 20 converged.

**Correction**: the project page links the authors' MuJoCo simulator, https://github.com/jsll/MuJoCo-simulating-prehensile-pushing, with one example trajectory for each object. We did not run it. It does not contain the goals of Table I.

**Final run from a fresh clone of the branch** (2 CPUs, 1 min 15 s together with the cone tests):

```
[demo] PASS our cone code with the cosine of optimizer.py:113 equals the authors' cones (largest gap 2.4e-14)
[demo] with the sine put right, 61 % of the authors' cone edges lie more than 1 degree outside the cone
[demo] planning 4 square problems, pushers + velocity + position + time, README weights ...
[demo] median: 34.6 s, 3.51 mm, 1.1 deg, goal distance 0.0063, objective 0.0057
[demo] PASS SLSQP converged in 4 of 4 problems
[demo] PASS our integration of the twists gives the returned end pose (gap 0.0e+00)
[demo] FAIL median goal distance <= 1e-5 (paper: 1e-6 to 1e-7)
[demo] PASS one pusher per step (p >= 0.99) in 100 % of the steps
[demo] PASS twists inside the motion cone as shipped: 100 %
[demo] FAIL twists inside the motion cone with the correct sine: 58 %
[demo] RESULT: FAIL (5/7 checks)
```

The demo ends with exit code 1, as above.
