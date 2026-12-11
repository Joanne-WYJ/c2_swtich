"""Summarize seeded live runs and generate a LaTeX table for Chapter 2."""

import argparse
import csv
import json
import statistics
from pathlib import Path


SCENES = {"original": "基准场景", "F02": "几何扰动场景"}
METHODS = {"D": "本文方法", "quan": "Quan适配", "bian": "边疆适配"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(root, seeds):
    result_root = root / "results"
    rows = []
    for seed in seeds:
        source = (result_root / "live_async" if seed == 42 else
                  result_root / "multiseed" / f"seed_{seed}")
        for case in SCENES:
            for method in METHODS:
                stem = f"{case}_{method}"
                run = read(source / f"{stem}_run.json")
                metrics = read(source / f"{stem}_metrics1019.json")
                rows.append({
                    "seed": seed,
                    "case": case,
                    "method": method,
                    "joint_pass": bool(run["joint_pass"]),
                    "duration_s": float(metrics["duration"]),
                    "low_s": float(metrics["low_s"]),
                    "coverage_percent": float(metrics["full_coverage"]),
                    "J3": float(metrics["J_jerk"]),
                    "J4": float(metrics["J_snap"]),
                    "max_tracking_error_m": float(metrics["max_err"]),
                    "min_obstacle_clearance_m": float(metrics["min_clear"]),
                    "B5_entries": "/".join(map(str, metrics["entries"])),
                })
    return rows


def mean_sd(values, digits=2):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return rf"{mean:.{digits}f}\pm{sd:.{digits}f}"


def tex_table(rows, seeds):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{不同风场与扰动随机种子下的独立进程闭环结果汇总（种子 {', '.join(map(str, seeds))}，每组 $n={len(seeds)}$）}}",
        r"\label{tab:multiseed-live}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"场景 & 方法 & 联合通过 & 成功任务时间/s & 内部低速/s & 全图覆盖率/\% & $J_4$ \\",
        r"\midrule",
    ]
    for case in SCENES:
        for method in METHODS:
            group = [x for x in rows if x["case"] == case and x["method"] == method]
            passed = [x for x in group if x["joint_pass"]]
            time = (f"{statistics.mean(x['duration_s'] for x in passed):.2f}"
                    if passed else "---")
            low = "$" + mean_sd([x["low_s"] for x in group]) + "$"
            coverage = "$" + mean_sd([x["coverage_percent"] for x in group]) + "$"
            j4_values = [x["J4"] for x in group]
            if max(j4_values) - min(j4_values) < 1e-8:
                j4 = f"{statistics.mean(j4_values):.2f}"
            else:
                j4 = "$" + mean_sd(j4_values) + "$"
            lines.append(
                f"{SCENES[case]} & {METHODS[method]} & {len(passed)}/{len(group)} & "
                f"{time} & {low} & {coverage} & {j4} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 21, 42])
    args = parser.parse_args()
    root = args.root.resolve()
    seeds = args.seeds
    rows = records(root, seeds)

    summary_path = root / "results" / "multiseed_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    tex_path = root / "Chapter2-LaTeX" / "generated" / "multiseed_results.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(tex_table(rows, seeds), encoding="utf-8")
    print("Wrote results/multiseed_summary.csv")
    print("Wrote Chapter2-LaTeX/generated/multiseed_results.tex")
    for case in SCENES:
        for method in METHODS:
            group = [x for x in rows if x["case"] == case and x["method"] == method]
            passed = [x for x in group if x["joint_pass"]]
            durations = [x["duration_s"] for x in passed]
            time = f"{statistics.mean(durations):.2f}s" if durations else "no passing run"
            print(f"{case:8s} {method:5s}: pass={len(passed)}/{len(group)}, T_pass={time}, "
                  f"low={mean_sd([x['low_s'] for x in group])}, "
                  f"coverage={mean_sd([x['coverage_percent'] for x in group])}")


if __name__ == "__main__":
    main()
