"""Run V10.19-R1-D and independent baselines against the same frozen simulator."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
import zipfile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

SOURCE_SHA256 = "2a631b777eaff852933bf9e0eaad54106eb3df7947164769938470191dcf1048"
CASES = ("original", "F02")
METHODS = ("D", "quan", "bian", "schedule")
ARCHIVE_LABELS = {
    "D": ("v1019_results", "D_r1"),
    "A": ("v1018_results", "sched_r2"),
    "B": ("v1018_results", "joint_r2"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=_json_value,
                               allow_nan=False) + "\n", encoding="utf-8")


def _json_value(value):
    return value.tolist()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def setup(source, directory):
    if source.is_file():
        if digest(source) != SOURCE_SHA256:
            raise ValueError("The supplied ZIP differs from the frozen source.")
        with zipfile.ZipFile(source) as archive:
            for entry in archive.infolist():
                if not (directory / entry.filename).resolve().is_relative_to(directory):
                    raise ValueError(entry.filename)
            archive.extractall(directory)
    else:
        shutil.copytree(source, directory, dirs_exist_ok=True)
    sys.path.insert(0, str(directory / "old106"))


def environment():
    return dict(
        runner="V10.19-R1-D frozen", source_archive_sha256=SOURCE_SHA256,
        python=platform.python_version(), os=platform.platform(), cpu=platform.processor(),
        logical_cpus=os.cpu_count(),
        libraries={name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
        threads={key: os.environ[key] for key in
                 ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")},
    )


def scene(root, case):
    import numpy as np
    import adaptive_city
    import online_runner
    import runner1019_r1 as runner

    geometry = read(root / "old106" / "F02_geometry.json") if case == "F02" else None
    boxes = np.asarray(geometry["boxes"]) if geometry else adaptive_city.BOXES
    runner.BOXES = online_runner.BOXES = boxes
    return geometry


def get_solver(method):
    from runner1019_r1 import sm
    from mechanisms import solve_bian, solve_quan, solve_schedule

    return {"D": sm.solve_d, "quan": solve_quan, "bian": solve_bian,
            "schedule": solve_schedule}[method]


def sim_options(opts, end=270.):
    import runner1019_r1 as runner

    return runner.Opts(n_agents=5, seed=opts["seed"], dt=opts["dt"], init_pos_dev=opts["dev"],
                       wind_scale=opts["wind"], prior="moderate", obs_mode="lumped",
                       rot_obs=True, rot_comp=True, log_every=1, t_end=end)


def evaluate(ref, log, label, opts, output):
    import audit1019
    import runner1019_r1 as runner

    runner.OUT = audit1019.OUT = output
    runner.eval_metrics(ref, log, label, opts)
    return audit1019.one(label, output)


def live(root, case, method, execution, output, seed=42):
    import runner1019_r1 as runner

    runner.solve = get_solver(method)
    geometry = scene(root, case)
    label = f"{case}_{method}"
    output.mkdir(parents=True, exist_ok=True)
    opts = dict(label=label, radius=24., slot=3., seed=int(seed), dt=.01, wind=1.,
                dev=0., policy="regular_only", mode="moving", blind=False,
                inject=False, event=execution == "event")
    if geometry:
        write(output / f"{label}_truth.json", geometry)
    ref = runner.MovingRef(opts["radius"], opts["dt"], opts["slot"],
                           async_worker=not opts["event"], policy=opts["policy"])
    tic = time.perf_counter()
    try:
        log = runner.run(sim_options(opts), ref, runner.build_scene())
        seconds = time.perf_counter() - tic
        result = evaluate(ref, log, label, opts, output)
        record = dict(case=case, method=method, seed=int(seed), mode=execution, simulator_elapsed=seconds,
                      joint_pass=result["joint_pass"], safe_stop=result["safe_stop"],
                      physical_log=digest(output / f"{label}.npz"))
        write(output / f"{label}_run.json", record)
        return record
    finally:
        ref.close()


class TraceReference:
    def __init__(self, segments):
        import runner1019_r1 as runner

        self.segments = segments
        self.delta = runner.Q0.copy()
        self.T = [0., 0., 0., 0.]
        self.z_safe = self.h_max = float("nan")

    def desired(self, t):
        import numpy as np
        import runner1019_r1 as runner

        state = runner.asdict(runner.trajectory(self.segments, t))
        state["yaw"] = np.zeros(np.shape(t))
        return state

    def center(self, t):
        import runner1019_r1 as runner

        return tuple(runner.trajectory(self.segments, t)[:3].mean(axis=1))

    def phase(self, t):
        return 2


def replay(root, case, method, output):
    import numpy as np
    import audit1018
    import runner1019_r1 as runner

    folder, suffix = ARCHIVE_LABELS[method]
    archive = root / "old106" / folder
    label = f"{case}_{suffix}"
    opts_and_results = read(archive / f"{label}.json")
    opts = opts_and_results["opts"]
    geometry = scene(root, case)
    output.mkdir(parents=True, exist_ok=True)
    if geometry:
        write(output / f"{label}_truth.json", geometry)
    segs = audit1018.loadseg(archive / f"{label}_segments.json")
    log = runner.run(sim_options(opts, opts_and_results["duration"]),
                     TraceReference(segs), runner.build_scene())
    ref = runner.MovingRef(opts["radius"], opts["dt"], opts["slot"],
                           async_worker=False, policy=opts["policy"])
    ref.segs = segs
    ref.events = read(archive / f"{label}_events.json")
    ref.sensor.events = read(archive / f"{label}_sensing.json")
    ref.monitor = read(archive / f"{label}_monitor.json")
    pos_error = float(np.linalg.norm(log["p"][-1] - runner.pos3(runner.X1, runner.Q0), axis=-1).max())
    speed = float(np.linalg.norm(log["v"][-1], axis=-1).max())
    ref.reached = pos_error <= .12 and speed <= .15
    ref.reason = opts_and_results["reason"]
    result = evaluate(ref, log, label, opts, output)
    official = read(root / "old106" / "v1019_results" / f"{label}_metrics1019.json")
    keys = ("J_shape", "J", "TV", "J_jerk", "J_snap", "max_err", "max_v", "max_a")
    differences = {k: float(result[k] - official[k]) for k in keys if k in official}
    if (max(map(abs, differences.values()), default=0.) > 2e-6
            or result["joint_pass"] != official["joint_pass"]):
        raise RuntimeError(f"{label} replay mismatch against archive: {differences}")
    record = dict(case=case, method=method, mode="archive_control_replay", label=label,
                  archived_minus_replay_checks=sorted(k for k, x in opts_and_results["checks"].items()
                                                     if x != result["checks"].get(k)),
                  replay_minus_archived=differences, joint_pass=result["joint_pass"],
                  physical_log=digest(output / f"{label}.npz"))
    write(output / f"{label}_run.json", record)
    return record


def audit_original(root, source):
    import audit1019

    audit1019.OUT = source
    results = []
    for case in CASES:
        label = f"rerun_{case}_D"
        results.append(audit1019.one(label, source))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("live", "replay", "audit-original"))
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execution", choices=("async", "event"), default="async")
    parser.add_argument("--case", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--method", nargs="+", choices=(*METHODS, "A", "B"))
    parser.add_argument("--seed", type=int, default=42,
                        help="wind and disturbance seed for live runs (default: 42)")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="frozen_v1019_") as scratch:
        root = Path(scratch).resolve()
        setup(args.frozen.resolve(), root)
        write(output / "environment.json", environment())
        if args.phase == "audit-original":
            audit_original(root, output)
            return
        cases = args.case
        methods = args.method or (("D", "quan", "bian") if args.phase == "live" else ("D", "A", "B"))
        if not set(methods) <= (set(METHODS) if args.phase == "live" else ARCHIVE_LABELS.keys()):
            parser.error("method does not belong to this phase")
        for case in cases:
            for method in methods:
                label = f"{case}_{method}"
                if (output / f"{label}.log").exists():
                    raise FileExistsError(f"Use a fresh output folder. Existing run {label}")
                print(f"Running {args.phase} {args.execution} {label}", flush=True)
                with (output / f"{label}.log").open("w", encoding="utf-8") as stream:
                    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                        result = (live(root, case, method, args.execution, output, seed=args.seed)
                                  if args.phase == "live"
                                  else replay(root, case, method, output))
                print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
