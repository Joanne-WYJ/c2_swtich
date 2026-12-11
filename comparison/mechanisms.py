"""Local mechanism adapters for the frozen planner interface.

Only the observed snapshot, committed prefix and ordinary planner inputs enter
the worker. The numerical plant and mission evaluator are owned by the runner.
"""

import copy
import time

import numpy as np
from scipy.optimize import minimize


def _normalized_adjacency(points):
    differences = points[..., :, None, :] - points[..., None, :, :]
    adjacency = np.sum(differences**2, axis=-1)
    degree = np.maximum(adjacency.sum(axis=-1), 1e-12)
    weights = 1.0 / np.sqrt(degree)
    inverse_degrees = weights[..., :, None] * weights[..., None, :]
    return adjacency * inverse_degrees, differences, degree, inverse_degrees


def graph_matrix(points):
    return _normalized_adjacency(points)[0]


def graph_cost(points, goal):
    matrix, differences, degree, inverse_degrees = _normalized_adjacency(points)
    residual = matrix - goal
    degree_gradient = -2.0 * np.sum(residual * matrix, axis=-1) / degree
    adjacency_gradient = 2.0 * residual * inverse_degrees + degree_gradient[..., :, None]
    gradient = 2.0 * np.einsum(
        "...ij,...ijd->...id", adjacency_gradient + adjacency_gradient.swapaxes(-1, -2), differences,
    )
    return np.sum(residual**2, axis=(-2, -1)), gradient


def _bottleneck_target(local, start, finish, q0, radius, extra, config, order):
    cuts = sorted({z for a, b, *_ in local.events for z in (a, b)})
    profiles = [(a, b, *local.profile((a + b) / 2, 0.0))
                for a, b in zip(cuts, cuts[1:]) if b >= start - 2.0 and a <= finish + 2.0]
    if not profiles:
        return None
    a, b, lower, upper = min(profiles, key=lambda v: (v[3] - v[2], v[0]))
    if upper - lower < 2 * (radius + extra):
        return None
    template = q0.copy()
    template[:, 1] = np.clip(template[:, 1], lower + radius + extra, upper - radius - extra)
    candidates = [q for spread in (False, True)
                  if (q := config(template, order, spread)) is not None]
    if not candidates:
        return None
    return a, b, min(candidates, key=lambda q: np.sum((q - q0)**2))


def _make_problem(old, bundle, release, local, mechanism):
    import continuous1017 as co
    import moving_trajectory as mt
    import rolling1018 as ro
    from motion_v10 import DH, DV, EXTRA, ORDER, PAIRS, Q0, RP, ZB, config

    changes = [i for i, segment in enumerate(bundle) if not segment["travel"]]
    stop = ro.endof(old + bundle)
    times = mt.grid(release, stop, .20)
    progress = co.progress(old + bundle, times)
    base = mt.evaluate(old + bundle, times)[0][..., [0, 2]]
    bounds = [(-.40, .40)] * (10 * max(0, len(changes) - 1)) + [(-.25, .25)] * (20 * len(changes))
    design = np.zeros((len(times), 5, 2, len(bounds)))
    # The coordinate before the final index identifies the member and dimension.
    flat_design = design.reshape(len(times), 10, -1)
    offset = 10 * max(0, len(changes) - 1)
    coord = np.arange(10)
    for j, k in enumerate(changes):
        e = bundle[k]
        u = (times - e["t0"]) / e["T"]
        step = mt.step(u)
        if j:
            flat_design[:, coord, 10 * (j - 1) + coord] -= step[:, None]
        if j + 1 < len(changes):
            flat_design[:, coord, 10 * j + coord] += step[:, None]
        for n, basis in enumerate(co.BD[0]):
            weights = np.where((u > 0) & (u < 1), basis(np.clip(u, 0., 1.)), 0.)
            flat_design[:, coord, offset + 20 * j + 10 * n + coord] = weights[:, None]

    def decode(parameters):
        revised = copy.deepcopy(bundle)
        shift = np.zeros((5, 2))
        for k, e in enumerate(revised):
            e["p0"] = e["p0"] + shift
            if k in changes:
                j = changes.index(k)
                shift = parameters[10*j:10*j+10].reshape(5, 2) if j + 1 < len(changes) else np.zeros((5, 2))
                correction = parameters[offset+20*j:offset+20*j+20].reshape(2, 5, 2)
                e["correction"] = np.asarray(e.get("correction", np.zeros((2, 5, 2)))) + correction
            e["p1"] = e["p1"] + shift
            e["q1"] = e["q1"] + shift
        return revised

    goal = graph_matrix(Q0)
    graph_scale = max(float(graph_cost(base, goal)[0].mean()), .02)
    gate = _bottleneck_target(
        local, float(base[..., 0].min()), float(base[..., 0].max()), Q0, RP, EXTRA, config, ORDER,
    ) if mechanism == "bian" else None
    gate_record = None if gate is None else dict(x_min=gate[0], x_max=gate[1], target=gate[2])
    # Freeze the separating face from the certified seed while designing a perturbation.
    box_faces = []
    for lo, hi in zip(local.lo, local.hi):
        faces = np.concatenate((lo - base, base - hi), axis=-1)
        idx = np.argmax(faces, axis=-1)
        normals = np.eye(2)[idx % 2] * np.where(idx < 2, -1.0, 1.0)[..., None]
        bound = np.take_along_axis(np.r_[-lo, hi], idx.reshape(-1), axis=0).reshape(idx.shape)
        box_faces.append((normals, bound))
    pair_scale = np.array([DH + .002, DV + .004])

    def merit(position, center):
        if mechanism == "quan":
            vals, deriv = graph_cost(position, goal)
            return vals / graph_scale, deriv / graph_scale
        target = np.broadcast_to(Q0, position.shape).copy()
        if gate is not None:
            a, b, narrow = gate
            distance = np.maximum(np.maximum(a - center, center - b), 0.)
            blend = np.maximum(1.0 - distance / 3.0, 0.)
            target += blend[:, None, None] * (narrow - Q0)
        residual = position - target
        residual[:, :, 0] -= center[:, None]
        return np.sum(residual**2, axis=(1, 2)) / 5.0, 2.0 * residual / 5.0

    def objective(parameters):
        position = base + np.einsum("tijd,d->tij", design, parameters)
        cost, gradient = merit(position, progress)
        # Soft model guides the step. The common full 3-D certificate decides admission.
        for i, j in PAIRS:
            delta = (position[:, i] - position[:, j]) / pair_scale
            deficit = np.maximum(1.0001 - np.sum(delta**2, axis=-1), 0.0)
            cost += 30.0 * deficit**2
            force = -120.0 * deficit[:, None] * delta / pair_scale
            gradient[:, i] += force
            gradient[:, j] -= force
        for normals, bound in box_faces:
            deficit = np.maximum(.001 + bound - np.sum(position * normals, axis=-1), 0.)
            cost += 30.0 * np.sum(deficit**2, axis=1)
            gradient -= 60.0 * deficit[..., None] * normals
        z = position[..., 1]
        below = np.maximum(ZB[0] + RP + EXTRA - z, 0.)
        above = np.maximum(z - (ZB[1] - RP - EXTRA), 0.)
        cost += 30.0 * np.sum(below**2 + above**2, axis=-1)
        gradient[..., 1] += 60.0 * (above - below)
        cost_grad = np.einsum("tijd,tij->d", design, gradient) / len(times)
        return float(cost.mean() + .01 * (parameters @ parameters)), cost_grad + .02 * parameters

    def score(candidate):
        end = ro.endof(old + candidate)
        ts = mt.grid(release, end, .10)
        desired = mt.evaluate(old + candidate, ts)
        vals, _ = merit(desired[0][..., [0, 2]], co.progress(old + candidate, ts))
        return float(np.mean(vals) + .75 * (end - release) / max(stop - release, .01))

    return bounds, objective, decode, score, gate_record


def _rescale(old, bundle, k, dt, deadline):
    import continuous1017 as co
    import moving_trajectory as mt
    import rolling1018 as ro

    segment = bundle[k]
    t = mt.grid(segment["t0"], segment["t0"] + segment["T"], .025)
    change = co.increment(segment, t)
    change[0] += segment["p0"]
    path = mt.to3(change)
    # A common time factor upper-bounds all member velocity/acceleration demands.
    factor = max(.80, np.linalg.norm(path[1], axis=-1).max() / 2.54,
                 np.sqrt(np.linalg.norm(path[2], axis=-1).max() / 2.09))
    factor = min(.98, float(factor))
    for fraction in (1., .5, .25):
        if time.perf_counter() >= deadline:
            return
        duration = ro.quant(segment["T"] * (1. - fraction * (1. - factor)), dt)
        shift = duration - segment["T"]
        if shift >= -.009:
            continue
        trial = copy.deepcopy(bundle)
        trial[k]["T"] = duration
        for remaining in trial[k+1:]:
            remaining["t0"] += shift
        all_segments = old + trial
        if any(all_segments[i]["t0"] < ro.endof(all_segments[:i-1]) - 1e-8
               for i in range(max(2, len(old)), len(all_segments))):
            continue
        if any(a["t0"] > b["t0"] - 1e-8 for a, b in zip(trial, trial[1:])):
            continue
        yield trial, shift


def _solve(snapshot, radius, old, station, shape, velocity, t, end, stopped,
           dt, slot, mode, inject, policy, feedback, mechanism):
    import auto_planner as ap
    import rolling1018 as ro
    # Import installs archived C4 evaluation and the prefix entry used by R1-D.
    import smooth1019_r1  # noqa: F401

    start = time.perf_counter()
    cutoff = start + slot - .17
    out = ro.solve(snapshot, radius, old, station, shape, velocity, t, end,
                   stopped, dt, slot, mode, inject, policy, feedback, arm="schedule")
    if out["chosen"] is None or inject or mechanism == "schedule":
        return out
    release = ro.quant(t + slot, dt)
    seed = out["bundle"]
    local = ap.AutoLocal(*snapshot, radius, tier="regular", policy=policy)
    decision = out["r"]["decision"]
    following = decision["rolling"].get("following")
    report = dict(method=mechanism, seed_count=len(seed), trials=[], geometry=False,
                  duration_changes=[], attempted=False)
    decision["comparison"] = report
    if time.perf_counter() >= cutoff - .12:
        report["reason"] = "seed_used_budget"
        return out

    bounds, objective, decode, score, gate = _make_problem(old, seed, release, local, mechanism)
    report["bottleneck"] = gate
    best = seed
    cert = out["chosen"][1]
    value = score(best)
    report["start_score"] = value

    def admit(candidate, name):
        nonlocal best, cert, value
        if time.perf_counter() >= cutoff - .07:
            return False
        score_ = score(candidate)
        if score_ >= value - 1e-6:
            report["trials"].append(dict(trial=name, reason="score", score=score_))
            return False
        if not ro.high(old, candidate, seed) or ro.next_sweep(old, candidate, following) > 7.99:
            report["trials"].append(dict(trial=name, reason="high_order_or_preview", score=score_))
            return False
        certified = ro.cert(old, candidate, local, .0025)
        report["trials"].append(dict(trial=name, reason="accepted" if certified["ok"] else "certificate",
                                     score=score_, certificate=certified))
        if not certified["ok"]:
            return False
        assert np.array_equal(candidate[-1]["q1"], seed[-1]["q1"])
        best, cert, value = candidate, certified, score_
        return True

    if bounds and time.perf_counter() < cutoff - .14:
        report["attempted"] = True
        design_deadline = min(cutoff - .12, time.perf_counter() + .60)
        previous = np.zeros(len(bounds))

        def capped(x):
            nonlocal previous
            if time.perf_counter() >= design_deadline:
                raise ro.Cutoff()
            previous = x.copy()
            return objective(x)

        try:
            fit = minimize(capped, previous, jac=True, method="L-BFGS-B", bounds=bounds,
                           options=dict(maxiter=20, ftol=1e-9))
            previous = fit.x
            report["solver_status"] = str(fit.message)
        except ro.Cutoff:
            report["solver_status"] = "design_cutoff"
        for scale in (1., .5, .25, .1):
            if admit(decode(scale * previous), f"shape_{scale:g}"):
                report["geometry"] = True
                break

    for k in range(len(best)):
        if time.perf_counter() >= cutoff - .12:
            break
        for trial, shift in _rescale(old, best, k, dt, cutoff - .09):
            if admit(trial, f"time_{k}_{shift:.4f}"):
                report["duration_changes"].append(dict(segment=k, seconds=shift))
                break
    report["end_score"] = value
    out["bundle"] = best
    out["chosen"] = best[0], cert
    out["wall"] = time.perf_counter() - start
    return out


def solve_quan(*args):
    return _solve(*args, mechanism="quan")


def solve_bian(*args):
    return _solve(*args, mechanism="bian")


def solve_schedule(*args):
    return _solve(*args, mechanism="schedule")
