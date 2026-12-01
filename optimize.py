#!/usr/bin/env python3
"""
Shortest bubble-free process for each template / monomer / initiator / vacuum level.

Total time = infiltration time + cure time, where the cure ends when conversion
reaches alpha_done (heating is then switched off). A setting is feasible if
  (a) the bubble ratio R stays below 1 from the start of the cure until then, and
  (b) the acetone left at the plate centre (slowest point) when the matrix gels
      (conversion alpha_trap) is at most max_acetone_at_gel_vol_pct.
Without (b) the optimum is degenerate: below about 56 C acetone cannot boil, so
a cold cure of a plate still full of acetone counts as "bubble-free".

Free variables searched (all lists in the "optimize" block of the config):
  inf_hours_grid     infiltration durations tried
  cure_T_c           isothermal cure temperature after a ramp
  initiator_wt_pct   initiator loading
  prehold            optional pre-hold [T_C, minutes] before the ramp to cure T
                     (use [0, 0] for none); a pre-hold lets acetone leave at
                     higher D without boiling, at the price of time
  P_vac_kpa          vacuum levels (from the "process" block)

For every combination of the cure settings the shortest feasible infiltration
time is found by bisection on inf_hours_grid. This assumes feasibility only
improves with more infiltration (less acetone left), which --check verifies on
a sample of cases.

Usage
-----
  python3 optimize.py --config screen_config.json --out optimum
  python3 optimize.py --config screen_config.json --check
"""
import argparse
import csv
import itertools
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import screen as S


def schedule_str(T0, Tc, rate_c_per_min, pre, max_cure_h):
    """minute:C schedule: optional pre-hold, ramp to Tc, long isothermal hold."""
    Th, hold_min = pre
    pts, t, start = [(0.0, T0)], 0.0, T0
    if hold_min > 0:
        t += abs(Th - T0) / rate_c_per_min
        pts.append((t, Th))
        t += hold_min
        pts.append((t, Th))
        start = Th
    t += abs(Tc - start) / rate_c_per_min
    pts.append((t, Tc))
    t += max_cure_h * 60.0
    pts.append((t, Tc))
    return ",".join(f"{m:.3f}:{T:.2f}" for m, T in pts)


def _ok(r, lim):
    """Feasible: no bubbles, conversion target reached, and the acetone locked in
    at the gel point (slowest point of the plate) is at or below lim."""
    return (r["first"] is None and r["t_done"] is not None
            and r["gel_centre"] <= lim)


def best_for_initiator(tpl, mon, ini, g, pr, opt, snaps, grid_h):
    """Search the cure settings for one initiator; returns (best or None, n_set, n_ok)."""
    best, n_set, n_ok = None, 0, 0
    imax = len(grid_h) - 1
    lim = opt["max_acetone_at_gel_vol_pct"] / 100.0
    for wt, Tc, pre in itertools.product(opt["initiator_wt_pct"], opt["cure_T_c"],
                                         opt["prehold"]):
        n_set += 1
        sched = schedule_str(pr["T_inf_c"], Tc, opt["ramp_c_per_min"], pre,
                             opt["max_cure_hours"])
        cache = {}

        def trial(i):
            if i not in cache:
                cache[i] = S.cure(tpl, mon, ini, g, pr, snaps[grid_h[i]], wt, sched,
                                  alpha_stop=opt["alpha_done"], stop_on_bubble=True)
            return cache[i]

        if not _ok(trial(imax), lim):
            continue
        lo, hi = 0, imax
        while lo < hi:
            mid = (lo + hi) // 2
            if _ok(trial(mid), lim):
                hi = mid
            else:
                lo = mid + 1
        r = trial(lo)
        n_ok += 1
        total = grid_h[lo] + r["t_done"] / 3600.0
        if best is None or total < best["total_h"]:
            best = dict(total_h=total, t_inf_h=grid_h[lo], cure_h=r["t_done"] / 3600.0,
                        T_cure_c=Tc, wt_pct=wt, prehold_c=pre[0], prehold_min=pre[1],
                        peak_R=r["peak_R"], T_peak_c=r["T_peak"],
                        acetone_start_centre_pct=100 * snaps[grid_h[lo]][-1, -1],
                        acetone_gel_centre_pct=100 * r["gel_centre"],
                        acetone_done_centre_pct=100 * r["phi"][-1, -1],
                        initiator_left_pct=100 * r["I_frac"])
    return best, n_set, n_ok


def task(args):
    tpl, mon, inis, pr, grid, opt = args
    grid_h = sorted(opt["inf_hours_grid"])
    g = S.geometry(tpl, mon, grid)
    snaps, _, phi_vac = S.infiltrate(g, pr, grid_h, None)
    rows = []
    for ini in inis:
        best, n_set, n_ok = best_for_initiator(tpl, mon, ini, g, pr, opt, snaps, grid_h)
        row = dict(template=tpl["name"], monomer=mon["name"], initiator=ini["name"],
                   P_vac_kpa=pr["P_vac_kpa"], floor_pct=100 * phi_vac,
                   feasible=best is not None, n_settings=n_set, n_feasible=n_ok)
        if best:
            row.update(best)
        rows.append(row)
    return rows


def build_tasks(cfg, base):
    def load(key):
        rows = S.read_csv(os.path.join(base, cfg[key]))
        sel = cfg.get("select", {}).get(key, [])
        return [r for r in rows if not sel or r["name"] in sel]

    tpls, mons, inis = load("templates"), load("monomers"), load("initiators")
    for t in tpls:
        for k, v in (("solid_rho_g_cm3", 1.5), ("solid_cp_J_g_K", 1.7)):
            if not isinstance(t.get(k), float):
                t[k] = v
    opt = dict(cfg["optimize"])
    opt["inf_hours_grid"] = sorted(opt["inf_hours_grid"])
    tasks = []
    for tpl, mon, P in itertools.product(tpls, mons, cfg["process"]["P_vac_kpa"]):
        pr = dict(cfg["process"])
        pr["P_vac_kpa"] = P
        pr["dt_hold_s"] = opt.get("dt_hold_s", 120.0)
        pr["t_max_hours"] = max(pr["t_max_hours"], opt["inf_hours_grid"][-1])
        tasks.append((tpl, mon, inis, pr, cfg["grid"], opt))
    return tasks, tpls, mons, inis, opt


FIELDS = ["template", "monomer", "initiator", "P_vac_kpa", "floor_pct", "feasible",
          "total_h", "t_inf_h", "cure_h", "T_cure_c", "wt_pct", "prehold_c",
          "prehold_min", "peak_R", "T_peak_c", "acetone_start_centre_pct",
          "acetone_gel_centre_pct", "acetone_done_centre_pct", "initiator_left_pct", "n_settings", "n_feasible"]


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                        for k, v in r.items()})


def overall_best(rows):
    """Best over vacuum levels for each template/monomer/initiator."""
    out = {}
    for r in rows:
        key = (r["template"], r["monomer"], r["initiator"])
        cur = out.get(key)
        if cur is None or (r["feasible"] and (not cur["feasible"] or r["total_h"] < cur["total_h"])):
            out[key] = r
    return list(out.values())


def print_ranked(best, top, alpha_done):
    feas = sorted([r for r in best if r["feasible"]], key=lambda r: r["total_h"])
    infeas = [r for r in best if not r["feasible"]]
    cols = [("rank", 5), ("template", 24), ("monomer", 8), ("initiator", 10),
            ("total_h", 8), ("infil_h", 8), ("cure_h", 7), ("T_cure", 7),
            ("wt%", 6), ("prehold", 10), ("P_vac", 6)]
    print(f"Shortest bubble-free total time (infiltration + cure to {100*alpha_done:.0f}% conversion)")
    print("".join(f"{c:<{w}}" for c, w in cols))
    for i, r in enumerate(feas[:top], 1):
        pre = "none" if r["prehold_min"] == 0 else f"{r['prehold_c']:.0f}C/{r['prehold_min']:.0f}m"
        vals = [i, r["template"], r["monomer"], r["initiator"], f"{r['total_h']:.2f}",
                f"{r['t_inf_h']:g}", f"{r['cure_h']:.2f}", f"{r['T_cure_c']:g}",
                f"{r['wt_pct']:g}", pre, f"{r['P_vac_kpa']:g}"]
        print("".join(f"{str(v):<{w}}" for v, (c, w) in zip(vals, cols)))
    print(f"\n{len(feas)} of {len(best)} combinations have a bubble-free option in the search space.")
    if infeas:
        print("No bubble-free option found for: " + "; ".join(
            f"{r['template']}/{r['monomer']}/{r['initiator']}" for r in infeas[:12])
            + (" ..." if len(infeas) > 12 else ""))
    return feas, infeas


def heatmap(best, tpls, mons, inis, path, alpha_done):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, ink2, bg = "#0b0b0b", "#52514e", "#fcfcfb"
    cmap = LinearSegmentedColormap.from_list("t", ["#e8f1fc", "#2a78d6"])
    rows = [t["name"] for t in tpls]
    cols = [(m["name"], i["name"]) for m in mons for i in inis]
    lookup = {(r["template"], r["monomer"], r["initiator"]): r for r in best}
    vals = [r["total_h"] for r in best if r["feasible"]]
    vmin, vmax = (min(vals), max(vals)) if vals else (0, 1)
    fig, ax = plt.subplots(figsize=(1.9 + 1.25 * len(cols), 1.3 + 0.75 * len(rows)),
                           facecolor=bg)
    ax.set_facecolor(bg)
    for i, tn in enumerate(rows):
        for j, (mn, inn) in enumerate(cols):
            r = lookup.get((tn, mn, inn))
            if r is None:
                continue
            if r["feasible"]:
                f = (r["total_h"] - vmin) / (vmax - vmin) if vmax > vmin else 0.0
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=cmap(f),
                                           edgecolor=bg, lw=2))
                sub = (f"{r['t_inf_h']:g} h + {r['cure_h']:.1f} h\n"
                       f"{r['T_cure_c']:g} C, {r['wt_pct']:g}%")
                ax.text(j + 0.5, i + 0.38, f"{r['total_h']:.1f} h", ha="center",
                        va="center", fontsize=10, color="white" if f > 0.55 else ink)
                ax.text(j + 0.5, i + 0.72, sub, ha="center", va="center", fontsize=6.5,
                        color="white" if f > 0.55 else ink2)
            else:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#ecebe7",
                                           edgecolor=bg, lw=2, hatch="///"))
                ax.text(j + 0.5, i + 0.5, "none", ha="center", va="center",
                        fontsize=9, color=ink2)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([j + 0.5 for j in range(len(cols))])
    ax.set_xticklabels([f"{m}\n{n}" for m, n in cols], fontsize=9, color=ink2)
    ax.set_yticks([i + 0.5 for i in range(len(rows))])
    ax.set_yticklabels(rows, fontsize=9, color=ink2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Shortest bubble-free total time: infiltration + cure to "
                 f"{100*alpha_done:.0f}% conversion (hatched = no option found)",
                 fontsize=10, color=ink, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=bg)


def check(cfg, base):
    """Verify the bisection against a brute-force scan on sample settings."""
    tasks, tpls, mons, inis, opt = build_tasks(cfg, base)
    grid_h = opt["inf_hours_grid"]
    tpl, mon, _, pr, grid, _ = tasks[0]
    g = S.geometry(tpl, mon, grid)
    snaps, _, _ = S.infiltrate(g, pr, grid_h, None)
    bad, n = 0, 0
    print(f"monotonicity check on {tpl['name']}/{mon['name']}, P_vac {pr['P_vac_kpa']:g} kPa")
    for ini, wt, Tc, pre in itertools.product(
            inis, opt["initiator_wt_pct"][:3], opt["cure_T_c"][::2], opt["prehold"][:2]):
        sched = schedule_str(pr["T_inf_c"], Tc, opt["ramp_c_per_min"], pre, opt["max_cure_hours"])
        flags = []
        for h in grid_h:
            r = S.cure(tpl, mon, ini, g, pr, snaps[h], wt, sched,
                       alpha_stop=opt["alpha_done"], stop_on_bubble=True)
            flags.append(_ok(r, opt['max_acetone_at_gel_vol_pct'] / 100.0))
        n += 1
        mono = all(flags[i] <= flags[i + 1] for i in range(len(flags) - 1))
        if not mono:
            bad += 1
            print("  NON-MONOTONE:", ini["name"], wt, Tc, pre, "".join("1" if f else "0" for f in flags))
    print(f"  {n} settings, {bad} non-monotone in infiltration time")
    return bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="screen_config.json")
    ap.add_argument("--out", default="optimum")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    base = os.path.dirname(os.path.abspath(a.config))
    with open(a.config) as f:
        cfg = json.load(f)
    if a.check:
        raise SystemExit(0 if check(cfg, base) else 1)

    tasks, tpls, mons, inis, opt = build_tasks(cfg, base)
    print(f"{len(tasks)} template/monomer/vacuum tasks, "
          f"{len(inis)} initiators, "
          f"{len(opt['initiator_wt_pct']) * len(opt['cure_T_c']) * len(opt['prehold'])} cure settings each")
    n = a.jobs or os.cpu_count() or 1
    if n > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=n) as ex:
            res = [r for rows in ex.map(task, tasks, chunksize=1) for r in rows]
    else:
        res = [r for t in tasks for r in task(t)]
    write_csv(res, a.out + ".csv")
    best = overall_best(res)
    print_ranked(best, a.top, opt["alpha_done"])
    heatmap(best, tpls, mons, inis, a.out + "_heatmap.png", opt["alpha_done"])
    print(f"wrote {a.out}.csv and {a.out}_heatmap.png")


if __name__ == "__main__":
    main()
