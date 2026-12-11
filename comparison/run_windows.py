"""Re-evaluate every archived R1-D nominal planning snapshot without feedback branching."""

import argparse
from itertools import permutations
from pathlib import Path
import tempfile
import time

from run_experiment import CASES, environment, get_solver, read, setup, write

import numpy as np


def windows(root, case, replay):
    import audit1018
    import continuous1017 as co
    import moving_trajectory as mt
    import runner1019_r1 as runner

    src = root / "old106" / "v1019_results"
    label = f"{case}_D_r1"
    events = read(src / f"{label}_events.json")
    sensing = read(src / f"{label}_sensing.json")
    segments = audit1018.loadseg(src / f"{label}_segments.json")
    opts = read(src / f"{label}.json")["opts"]
    committed = [event for event in events if event["kind"] == "commit"]
    launches = [event for event in events if event["kind"] == "launch"]
    solved = {event["t"]: event for event in events if event["kind"] == "solve"}
    with np.load(replay / f"{label}.npz") as log:
        ts, positions, velocities = log["t"], log["p"], log["v"]
    for launch in launches:
        t = launch["t"]
        i = int(round(t / opts["dt"]))
        if abs(ts[i] - t) > 1e-7:
            raise ValueError(f"No replay state at {t}")
        info = solved.get(t)
        if not info:
            raise ValueError(f"Missing nominal R1-D solve event {case} {t}")
        p = np.asarray(info["sensor_centers"])
        v = np.asarray(info["planning_v"])
        np.testing.assert_allclose(p, positions[i], rtol=0., atol=1e-7)
        np.testing.assert_allclose(v, velocities[i], rtol=0., atol=1e-7)
        available = [event for event in sensing if event["t"] <= t + 1e-9]
        ids = [ob["id"] for ob in available]
        assert sorted(ids) == info["observed_ids"]
        boxes = np.asarray([ob["box"] for ob in available]).reshape(-1, 6)
        n_old = sum(c["bundle_count"] for c in committed if c["t"] < t - 1e-9)
        old = segments[:n_old]
        match = next((c for c in committed if c["solve_t"] == t), None)
        archived_new = segments[n_old:n_old + match["bundle_count"]] if match else []
        end = launch["old_end"]
        stopped = not launch["moving"]
        station = launch["endpoint"]
        shape = old[-1]["q1"].copy() if old else runner.Q0.copy()
        qs = positions[:i+1, :, [0, 2]].copy()
        qs[..., 0] -= co.progress(old, ts[:i+1])[:, None]
        unexecuted = 0.
        if end > t:
            future = mt.grid(t, end, .02)
            qf = mt.evaluate(old, future)[0][..., [0, 2]].copy()
            qf[..., 0] -= co.progress(old, future)[:, None]
            unexecuted = float(np.linalg.norm(np.diff(qf, axis=0), axis=-1).sum())
        feedback = dict(t=t, actual_tv=float(np.linalg.norm(np.diff(qs, axis=0), axis=-1).sum()),
                        unexecuted_tv=unexecuted)
        original_feedback = (info.get("decision") or {}).get("rolling", {}).get("feedback")
        if original_feedback:
            np.testing.assert_allclose(list(feedback.values()),
                                       [original_feedback[k] for k in feedback], rtol=0., atol=1e-7)
        args = ((boxes, p), opts["radius"], old, station, shape, v, t, end, stopped,
                opts["dt"], opts["slot"], "moving", False, opts["policy"], feedback)
        yield args, archived_new, ids, info


def window_metrics(args, bundle):
    import audit1018 as audit
    import moving_trajectory as mt
    import rolling1018 as ro

    old, release = args[2], ro.quant(args[6] + args[10], args[9])
    all_segments = old + bundle
    times = mt.grid(release, ro.endof(all_segments), .01)
    ref = mt.evaluate(all_segments, times)
    measures = audit.metrics(times, ref[0], all_segments)
    duration = float(times[-1] - release)
    return dict(target=bundle[-1]["s1"], target_q=bundle[-1]["q1"], count=len(bundle),
                interval=duration, shape=measures["shape"], shape_mean=measures["shape"] / duration,
                change=measures["TV"],
                jerk=float(np.trapezoid(np.sum(ref[3]**2, axis=(1, 2)), times)),
                snap=float(np.trapezoid(np.sum(ref[4]**2, axis=(1, 2)), times)))


def run_window(args, method, archived):
    import auto_planner
    import rolling1018

    start = time.perf_counter()
    output = get_solver(method)(*args)
    elapsed = time.perf_counter() - start
    local = auto_planner.AutoLocal(*args[0], args[1], tier="regular", policy=args[13])
    bundle = output.get("bundle") if output.get("chosen") else None
    record = dict(method=method, measured_wall=elapsed, solver_wall=output["wall"],
                  limit=args[10], reason=output["r"].get("reason"),
                  attempted_proposals=output["attempts"], decision=output["r"].get("decision"))
    if not bundle:
        record["status"] = "timeout" if elapsed > args[10] else "no_prefix"
        return record
    certificate = rolling1018.cert(args[2], bundle, local, .0025)
    record.update(certificate=certificate, bundle=bundle, metrics=window_metrics(args, bundle),
                  status="timeout" if elapsed > args[10] else "certified" if certificate["ok"] else "rejected",
                  same_archived_endpoint=bool(archived and abs(bundle[-1]["s1"] - archived[-1]["s1"]) < 1e-8
                                              and np.max(abs(bundle[-1]["q1"] - archived[-1]["q1"])) < 1e-8))
    return record


def local_assignment(args, archived, index):
    """Small CAT-ORA-style objective with exact straight-line normalized separation."""
    import motion_v10 as motion
    import rolling1018 as ro
    from run_integration import segment_check

    segment = archived[index]
    left, right = segment["p0"], segment["p1"]
    x = np.r_[left[:, 0], right[:, 0]]
    record = dict(index=index, start=segment["s0"], target=segment["s1"], duration=segment["T"])
    if not (x.max() <= motion.TURN0 or x.min() >= motion.TURN1):
        return dict(record, status="out_of_scope_turn")
    radius = motion.RP + .001
    if x.max() - x.min() + 2 * motion.RP > 8. - 1e-8:
        return dict(record, status="out_of_scope_sweep")
    xyz = lambda points: np.column_stack((points[:, 0], motion.yr(points[:, 0]), points[:, 1]))
    p0, p1 = xyz(left), xyz(right)
    pair_scale = np.array([motion.DH + .002, motion.DH + .002, motion.DV + .004])
    pi, pj = motion.PAIRS.T
    boxes, centers = args[0]

    def evaluate(perm):
        target = p1[list(perm)]
        delta = target - p0
        start = (p0[pi] - p0[pj]) / pair_scale
        relative = (delta[pi] - delta[pj]) / pair_scale
        alpha = np.clip(-np.sum(start * relative, axis=1)
                        / np.maximum(np.sum(relative**2, axis=1), 1e-30), 0., 1.)
        margin = float(np.min(np.linalg.norm(start + alpha[:, None] * relative, axis=1)) - 1.)
        if margin < -1e-9:
            return None
        lo = np.minimum(p0, target) - motion.RP - motion.EXTRA
        hi = np.maximum(p0, target) + motion.RP + motion.EXTRA
        far = np.maximum(abs(lo[:, None] - centers[None]), abs(hi[:, None] - centers[None]))
        if np.any(np.linalg.norm(far, axis=-1).min(axis=1) > args[1] - 1e-8):
            return None
        chord = segment_check(np.array([p0, target]), np.array([0., 1.]), boxes, motion.ZB,
                              radius, pair_scale[0], pair_scale[2])
        if not chord["seg_ok"]:
            return None
        longest = float(np.linalg.norm(delta, axis=1).max())
        ideal = max(motion.S1 * longest / 2.55, np.sqrt(motion.S2 * longest / 2.10))
        return dict(assignment=perm, max_chord=longest, time_c4=ro.quant(ideal, args[9]),
                    pair_margin=margin)

    identity = tuple(range(len(p0)))
    fixed = evaluate(identity)
    feasible = [x for perm in permutations(identity) if (x := evaluate(perm)) is not None]
    best = min(feasible, key=lambda x: (x["max_chord"], x["assignment"])) if feasible else None
    return dict(record, status="evaluated", evaluated=120, feasible=len(feasible),
                fixed_slots=fixed, free_slots=best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="windows_v1019_") as scratch:
        root = Path(scratch).resolve()
        setup(args.frozen.resolve(), root)
        # Establish the same imports/hooks as the online runner before reading back prefixes.
        get_solver("D")
        records = []
        methods = ("D", "quan", "bian")
        for case in CASES:
            for args_, archived, ids, original in windows(root, case, args.replay):
                i = len(records) % len(methods)
                record = dict(case=case, t=args_[6], station=args_[3], seen_ids=ids,
                              committed=len(args_[2]), moving=not args_[8],
                              truth="frozen sensor events only",
                              archived=window_metrics(args_, archived) if archived else None,
                              archived_solve_wall=original["seconds"], methods=[],
                              assignment=[local_assignment(args_, archived, j)
                                          for j, e in enumerate(archived) if not e["travel"]])
                for method in methods[i:] + methods[:i]:
                    record["methods"].append(run_window(args_, method, archived))
                records.append(record)
                print(case, args_[6], [(x["method"], x["status"]) for x in record["methods"]], flush=True)
                write(args.out / "windows.json", dict(environment=environment(), complete=False, records=records))
        write(args.out / "windows.json", dict(environment=environment(), complete=True, records=records))


if __name__ == "__main__":
    main()
