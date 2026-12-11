"""Build CSV, thesis tables, and figures directly from the numeric evidence."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import median
import tempfile

from run_experiment import CASES, read, setup, write

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

METHODS = ("D", "quan", "bian")
NAMES = {"D": "本文方法", "quan": "Quan基线", "bian": "边疆基线"}
SCENES = {"original": "基准场景", "F02": "几何扰动场景"}
EN_SCENES = {"original": "Baseline", "F02": "Geometry perturbation"}
CONFIG_NAMES = {
    "A": "仅滚动调度", "B": "基础联合优化", "C": "速度桥接",
    "D": "高阶平滑", "E": "扩展时长候选",
}
STATUSES = {
    "joint_pass": "通过", "reached_failed": "到达未通过",
    "safe_stop": "安全停止", "failed": "失败",
}
COLORS = {"D": "#1d4d75", "quan": "#b25832", "bian": "#287a5f"}


def csv_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def live_row(folder, phase, case, method, label):
    m = read(folder / f"{label}.json")
    metric = read(folder / f"{label}_metrics1019.json")
    audit = read(folder / f"{label}_audit1018.json")
    events = read(folder / f"{label}_events.json")
    collects = [x for x in events if x["kind"] == "collect"]
    decisions = [x["decision"].get("comparison") for x in events if x["kind"] == "commit"]
    decisions = [x for x in decisions if x is not None]
    if metric["joint_pass"]:
        status = "joint_pass"
    elif m["checks"]["reached"]:
        status = "reached_failed"
    elif metric["safe_stop"]:
        status = "safe_stop"
    else:
        status = "failed"
    return dict(
        mode=phase, case=case, method=method, label=label, status=status, reason=m["reason"],
        failures="|".join(m["failures"] + ([] if metric["quality"] else ["coverage_floor"])),
        entries="/".join(map(str, m["entries"])),
        duration=metric["duration"], final_x=m["final_x"], final_speed=m["final_speed"],
        low_s=metric["low_s"], low_count=metric["stops"], J_shape=metric["J_shape"],
        mean_shape=metric["mean_shape"], J=metric["J"], TV_m=metric["TV"],
        J_jerk=metric["J_jerk"], J_snap=metric["J_snap"], jerk_peak=metric["jerk_peak"],
        snap_peak=metric["snap_peak"], max_err_m=metric["max_err"], min_clear_m=metric["min_clear"],
        min_pair_margin=m["min_pair"], max_v=metric["max_v"], max_a=metric["max_a"],
        max_thrust=m["max_thrust"], max_torque=m["max_torque"],
        max_sweep_ref_m=metric["max_ref_sweep"], max_sweep_actual_m=metric["max_actual_sweep"],
        coverage_local_pct=metric["coverage"], owner_local_pct=metric["owner"],
        coverage_global_pct=metric["full_coverage"], coverage_floor=metric["quality"],
        launches=sum(x["kind"] == "launch" for x in events), commits=m["commits"],
        no_plan=m["no_plan_count"], rejects=m["reject_count"], timeout=m["timeout_count"],
        worker_max_s=metric["worker_max"] if phase != "event" else None,
        returned_solver_max_s=max((x["seconds"] for x in collects if x["seconds"] is not None), default=0.),
        clock_limit_s=m["opts"]["slot"], geometry_accepted=sum(x["geometry"] for x in decisions),
        time_changes=sum(len(x["duration_changes"]) for x in decisions),
        verified_commits=audit["certificate_checks"], state_error=audit["state_error"],
        sensing_error=audit["sensing_error"], reference_replay=audit["replay"],
    )


def live_rows(root):
    result = []
    for mode in ("async", "event"):
        for case in CASES:
            for method in METHODS:
                label = f"{case}_{method}"
                result.append(live_row(root / f"live_{mode}", mode, case, method, label))
    for case in CASES:
        result.append(live_row(root / "first_async", "first_async", case, "D", f"rerun_{case}_D"))
    return result


def window_rows(root):
    data = read(root / "windows" / "windows.json")
    if not data["complete"]:
        raise RuntimeError("The archived snapshot run is incomplete.")
    rows = []
    assignments = []
    for row in data["records"]:
        for item in row["methods"]:
            metric = item.get("metrics", {})
            rows.append(dict(case=row["case"], launch_s=row["t"], station=row["station"],
                             sensed_boxes=len(row["seen_ids"]), method=item["method"],
                             status=item["status"], wall_s=item["measured_wall"],
                             cpu_solver_wall_s=item["solver_wall"], slot_s=item["limit"],
                             same_archived_endpoint=item.get("same_archived_endpoint"),
                             target_m=metric.get("target"), shape=metric.get("shape"),
                             shape_mean=metric.get("shape_mean"), change_m=metric.get("change"),
                             J_jerk=metric.get("jerk"), J_snap=metric.get("snap"),
                             horizon_s=metric.get("interval"),
                             reason=item.get("reason")))
        for item in row["assignment"]:
            fixed = item.get("fixed_slots") or {}
            free = item.get("free_slots") or {}
            assignments.append(dict(case=row["case"], launch_s=row["t"], segment=item["index"],
                                    start=item["start"], end=item["target"], status=item["status"],
                                    options=item.get("evaluated"), feasible=item.get("feasible"),
                                    fixed_c4_s=fixed.get("time_c4"), free_c4_s=free.get("time_c4"),
                                    fixed_chord_m=fixed.get("max_chord"), free_chord_m=free.get("max_chord"),
                                    assignment="/".join(str(i + 1) for i in free.get("assignment", []))))
    return rows, assignments


def tex_table(caption, label, header, columns, rows):
    body = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
    return "\n".join((r"\begin{table}[htbp]", r"\centering\small", rf"\caption{{{caption}}}",
                      rf"\label{{{label}}}", rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}",
                      r"\toprule", " & ".join(header) + r" \\", r"\midrule", body,
                      r"\bottomrule", r"\end{tabular}", r"\end{table}", ""))


def result_tables(source, thesis, live, windows):
    original = source / "old106" / "v1019_results"
    labels = {"A": "sched_r2", "B": "joint_r2", "C": "C_r1", "D": "D_r1", "E": "E_r1"}
    history = []
    for case in CASES:
        for group, suffix in labels.items():
            row = read(original / f"{case}_{suffix}_metrics1019.json")
            history.append((SCENES[case], CONFIG_NAMES[group], f"{row['duration']:.2f}", f"{row['J_shape']:.2f}",
                            f"{row['TV']:.2f}", f"{row['J_jerk']:.2f}", f"{row['J_snap']:.2f}",
                            f"{row['low_s']:.2f}"))
    blocks = [tex_table(
        "在线规划配置消融结果。设置依次为仅滚动调度、基础联合优化、速度桥接、高阶平滑和扩展时长候选",
        "tab:archived", ("场景", "规划配置", "$T$/s", "$J_{\\mathrm{shape}}$", "$V_Q$/m",
                         "$J_3$", "$J_4$", "低速/s"), "llrrrrrr", history,
    )]
    for mode, desc in (("async", "独立进程"), ("event", "同步离散事件")):
        rows = []
        for x in live:
            if x["mode"] != mode:
                continue
            wall = x["worker_max_s"] if mode == "async" else x["returned_solver_max_s"]
            rows.append((SCENES[x["case"]], NAMES[x["method"]], STATUSES[x["status"]],
                         f"{x['duration']:.2f}", f"{x['coverage_global_pct']:.2f}",
                         f"{x['low_s']:.2f}", f"{wall:.3f}", str(x["timeout"])))
        blocks.append(tex_table(
            f"{desc}闭环实跑。历时包含未完成记录，覆盖为全图百分比，墙钟为已测最大值",
            "tab:live-" + mode, ("场景", "方法", "联合验收", "历时/s", "覆盖", "低速/s",
                                 "墙钟/s", "超时"), "lllrrrrr", rows,
        ))
    blocks.append(tex_table(
        "独立进程闭环的形变、调整量与高阶参考指标",
        "tab:live-shape", ("场景", "方法", "$J_{\\mathrm{shape}}$", "$J_{\\mathrm{shape}}/T$",
                          "$V_Q$/m", "$J_3$", "$J_4$"), "llrrrrr",
        [(SCENES[x["case"]], NAMES[x["method"]], f"{x['J_shape']:.2f}", f"{x['mean_shape']:.3f}",
          f"{x['TV_m']:.2f}", f"{x['J_jerk']:.2f}", f"{x['J_snap']:.2f}")
         for x in live if x["mode"] == "async"],
    ))
    blocks.append(tex_table(
        "相同感测快照下的逐窗计算。末端一致指终点站位及五机槽位与对应参考相同",
        "tab:windows", ("方法", "窗口数", "通过认证", "无前缀", "被拒", "超时", "一致", "最大墙钟/s"), "lrrrrrrr",
        [(NAMES[k], len(rr), sum(x["status"] == "certified" for x in rr),
          sum(x["status"] == "no_prefix" for x in rr), sum(x["status"] == "rejected" for x in rr),
          sum(x["status"] == "timeout" for x in rr),
          sum(x["same_archived_endpoint"] is True and x["status"] == "certified" for x in rr),
          f"{max(x['wall_s'] for x in rr):.3f}")
         for k in METHODS if (rr := [x for x in windows if x["method"] == k])],
    ))
    (thesis / "result_tables.tex").write_text("\n".join(blocks), encoding="utf-8")


def outputs(root, source, thesis, live, windows, assignments):
    csv_rows(root / "online_summary.csv", live)
    csv_rows(root / "window_summary.csv", windows)
    csv_rows(root / "local_assignment.csv", assignments)
    replay_runs = [read(p) for p in sorted((root / "replay").glob("*_run.json"))]
    max_error = max(abs(v) for x in replay_runs for v in x["replay_minus_archived"].values())
    comparison = {(x["case"], x["method"]): x for x in live if x["mode"] == "async"}
    ds = [comparison[c, "D"] for c in CASES]
    bs = [comparison[c, "bian"] for c in CASES]
    qs = [comparison[c, "quan"] for c in CASES]
    first = [x for x in live if x["mode"] == "first_async"]
    event = [x for x in live if x["mode"] == "event"]
    scored = [x for x in assignments if x["status"] == "evaluated"]
    free = [x for x in scored if x["free_c4_s"] is not None]
    improved = [x for x in free if x["fixed_c4_s"] is not None and x["free_c4_s"] < x["fixed_c4_s"]]
    windows_by_method = {k: dict(Counter(x["status"] for x in windows if x["method"] == k))
                         for k in METHODS}
    by_method = {
        k: {(x["case"], x["launch_s"]): x for x in windows
            if x["method"] == k and x["status"] == "certified" and x["same_archived_endpoint"]}
        for k in METHODS
    }
    pair_stats = {}
    pair_rows = []
    quantities = ("horizon_s", "shape_mean", "change_m", "J_jerk", "J_snap")
    for method in ("quan", "bian"):
        paired = sorted(by_method["D"].keys() & by_method[method].keys())
        deltas = []
        for case, launch in paired:
            other, base = by_method[method][case, launch], by_method["D"][case, launch]
            delta = {k: other[k] - base[k] for k in quantities}
            deltas.append(delta)
            pair_rows.append(dict(case=case, launch_s=launch, method=method, **delta))
        if deltas:
            pair_stats[method] = dict(count=len(deltas), **{k: median(d[k] for d in deltas) for k in quantities})
    if pair_rows:
        csv_rows(root / "window_paired_differences.csv", pair_rows)
    identical_logs = [f"{c}_{k}" for c in CASES for k in METHODS
                      if read(root / "live_async" / f"{c}_{k}_run.json")["physical_log"]
                      == read(root / "live_event" / f"{c}_{k}_run.json")["physical_log"]]
    write(root / "summary.json", dict(
        replay_records=len(replay_runs), replay_max_absolute_difference=max_error,
        assurance="Mechanism adaptations with shared front end; one trial per method and scene per execution mode.",
        online=live, window_results=windows_by_method, local_subproblems=len(assignments),
        local_evaluated=len(scored), local_feasible=len(free), local_improved_same_curve=len(improved),
        identical_async_event_npz=identical_logs, window_delta_against_D_median=pair_stats,
    ))
    result_tables(source, thesis, live, windows)
    counts = [sum(row["status"] == "joint_pass" for row in group) for group in (ds, qs, bs)]
    quan_note = ""
    if all(row["failures"] == "all_passages" for row in qs):
        quan_note = (rf"Quan基线在两种场景下均到达终点，B5的逐机进入次数为 "
                     rf"\texttt{{{qs[0]['entries']}}} 和 \texttt{{{qs[1]['entries']}}}，"
                     "均触发单次进入验收失败。")
    paired = ""
    if all(row["status"] == "joint_pass" for row in ds + bs):
        comparison_keys = ("mean_shape", "TV_m", "J_jerk", "J_snap")
        comparison_note = ""
        if all(d[k] < b[k] for d, b in zip(ds, bs) for k in comparison_keys):
            comparison_note = (r"表~\ref{tab:live-shape}显示，本文方法在两种场景下的平均形变、调整量"
                               r"和参考高阶积分均低于边疆基线。")
        paired = (rf" 在两种场景下均通过联合验收的运行中，边疆基线分别用时 {bs[0]['duration']:.2f} s"
                  rf"和 {bs[1]['duration']:.2f} s，本文方法分别用时 {ds[0]['duration']:.2f} s"
                  rf"和 {ds[1]['duration']:.2f} s。本文方法的内部低速时间分别为 {ds[0]['low_s']:.2f} s"
                  rf"和 {ds[1]['low_s']:.2f} s，边疆基线分别为 {bs[0]['low_s']:.2f} s"
                  rf"和 {bs[1]['low_s']:.2f} s。{comparison_note}")
    event_timeouts = sum(row["timeout"] for row in event)
    same = []
    for item in identical_logs:
        case, method = item.split("_", 1)
        same.append(f"{SCENES[case]}下{NAMES.get(method, method)}")
    log_note = "、".join(same) + "的同步和异步日志数据一致。" if same else ""
    window_note = ""
    if (q := pair_stats.get("quan")) and (b := pair_stats.get("bian")):
        window_note = (rf"在末端一致且通过认证的 {q['count']} 和 {b['count']} 个配对窗口上，"
                       rf"Quan基线和边疆基线相对于本文方法的窗口历时差中位数分别为 $ {q['horizon_s']:+.2f}$ s"
                       rf"与 $ {b['horizon_s']:+.2f}$ s，参考 $J_4$ 差中位数分别为 "
                       rf"$ {q['J_snap']:+.2f}$ 与 $ {b['J_snap']:+.2f}$。")
    notes = rf"""表~\ref{{tab:live-async}}的独立进程运行中，本文方法、Quan基线和边疆基线分别有 {counts[0]}、{counts[1]} 和 {counts[2]} 次通过联合验收。{quan_note}到达但未通过的运行仅报告历时和形变指标，成功时间比较限于通过联合验收的方法。{paired}

冻结入口的首轮异步复跑历时分别为 {first[0]['duration']:.2f} s与 {first[1]['duration']:.2f} s，验收状态分别为{STATUSES[first[0]['status']]}与{STATUSES[first[1]['status']]}，超时均有事件记录。表~\ref{{tab:live-event}}的同步组共 {sum(x['status'] == 'joint_pass' for x in event)} 条联合通过，记录了 {event_timeouts} 次规划超时。{log_note}六条历史轨迹重放的八项标量最大绝对差为 $ {max_error / 1e-13:.2f}\times10^{{-13}} $，重新计算通过状态与档案一致。

同一历史前缀下的预算、认证和方法终点见表~\ref{{tab:windows}}。每个方法共有 {len(windows)//3} 个规划窗口，记录包括历史未产生提交的请求。{window_note}CAT-ORA式直线分配诊断共考察 {len(assignments)} 个成员变形段，其中 {len(scored)} 段满足直航与扫掠适配条件，{len(free)} 段至少有一个分配通过几何检查。自由分配在 {len(improved)} 个已适配段缩短了与固定槽位采用同一 $C^4$ 时间形状时的运动下界。该时间指标以相同速度和加速度约束计算，若应用到原任务，还须维持成员巡检责任并重新满足跨窗接入和动力学执行要求。
"""
    (thesis / "result_notes.tex").write_text(notes, encoding="utf-8")


def save_plot(fig, target):
    fig.savefig(target.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(target.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def speed_plot(root, figures, rows):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.5), sharex=True, sharey=True, layout="constrained")
    duration = max(x["duration"] for x in rows if x["mode"] in ("async", "event"))
    for row, mode in enumerate(("async", "event")):
        for col, case in enumerate(CASES):
            ax = axes[row, col]
            for method, line in zip(METHODS, ("-", "--", "-.")):
                metrics = next(x for x in rows if (x["mode"], x["case"], x["method"]) == (mode, case, method))
                with np.load(root / f"live_{mode}" / f"{case}_{method}.npz") as data:
                    t, speed = data["t"], np.linalg.norm(data["v"], axis=-1).mean(axis=1)
                legend = {"D": "Proposed method", "quan": "Quan baseline", "bian": "Bian baseline"}
                ax.plot(t, speed, color=COLORS[method], ls=line, lw=1.35, label=legend[method])
                if metrics["status"] != "joint_pass":
                    ax.plot(t[-1], speed[-1], "x", color=COLORS[method], ms=6)
            name = "Async" if mode == "async" else "Event"
            ax.set_title(f"{EN_SCENES[case]} | {name}", loc="left", size=10)
            ax.axhline(.12, color=".50", ls=":", lw=.8)
            ax.grid(axis="y", lw=.5, color=".88")
            ax.set(xlim=(0, duration * 1.025), ylim=(0, 3.1))
            if col == 0:
                ax.set_ylabel("Mean speed (m/s)")
            if row == 1:
                ax.set_xlabel("Simulated time (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=9)
    save_plot(fig, figures / "live_speed")


def route_plot(root, figures, original, variant):
    fig = plt.figure(figsize=(10.4, 4.8), layout="constrained")
    for index, (case, boxes) in enumerate(zip(CASES, (original, variant)), 1):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        for b in boxes:
            ax.bar3d(*b[:3], *(b[3:] - b[:3]), color="#628098", alpha=.13,
                     zsort="average", edgecolor="#73828b", linewidth=.25)
        with np.load(root / "replay" / f"{case}_D_r1.npz") as data:
            positions = data["p"][::5]
        for i, color in enumerate(("#1d4d75", "#b25832", "#287a5f", "#9467bd", "#8c6327")):
            ax.plot(*positions[:, i].T, color=color, label=f"UAV {i+1}", lw=1.45)
        ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)",
               xlim=(-19, 41), ylim=(-12, 12), zlim=(0, 17))
        ax.set_box_aspect((2.6, 1., .95))
        ax.view_init(elev=25, azim=-63)
        ax.set_title(EN_SCENES[case], fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, frameon=False, loc="outside lower center", fontsize=9)
    save_plot(fig, figures / "route3d")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--thesis", required=True, type=Path)
    args = parser.parse_args()
    tables = args.thesis / "generated"
    figures = args.thesis / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    live = live_rows(args.out)
    windows, assignments = window_rows(args.out)
    with tempfile.TemporaryDirectory(prefix="summary_v1019_") as scratch:
        source = Path(scratch).resolve()
        setup(args.frozen.resolve(), source)
        import runner1019_r1 as runner

        variant = np.asarray(read(source / "old106" / "F02_geometry.json")["boxes"])
        outputs(args.out, source, tables, live, windows, assignments)
        speed_plot(args.out, figures, live)
        route_plot(args.out, figures, runner.BOXES, variant)


if __name__ == "__main__":
    main()
