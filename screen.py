#!/usr/bin/env python3
"""
Screening of templates x monomers x initiators x process settings for
(1) acetone removal during vacuum infiltration and
(2) bubble risk during thermal polymerization.

Inputs (all plain files, see screen_config.json):
  templates CSV   one row per template: geometry, porosity, permeabilities K,
                  characteristic pore radii r (both directions); optional
                  columns solid_rho_g_cm3, solid_cp_J_g_K, tau_h_s (heat
                  exchange time constant, overrides the config value)
  monomers CSV    one row per monomer (properties and kinetics, with sources)
  initiators CSV  one row per initiator (decomposition kinetics, gas yield)
  config JSON     process grid: vacuum levels, loadings, temperature schedules

Physics (the simplest consistent version)
-----------------------------------------
Permeability -> diffusivity.  For a bundle of tortuous capillaries of radius r,
    K = eps r^2 / (8 tau)        and        D_eff = D_free eps / tau
so the apparent diffusivity of the pore-liquid composition is
    D_a = D_free / tau = D_free * 8 K / (eps r^2).
This is evaluated separately along the grain (K_L, r_L, plate length) and
across it (K_T, r_T, plate thickness). The cross-grain in-plane direction is
long and neglected. A computed tau < 1 means K, r and eps are mutually
inconsistent; it is capped at 1 and flagged.

Infiltration: 2D quarter-plate diffusion of acetone out of the plate, faces
held at the Raoult floor for the vacuum level (gamma x p*acetone(T) = P_vac).

Cure: programmable temperature schedule; D(T, alpha) = D_a Arrhenius(T)
exp(-b_D alpha); the initiator depletes (first order, kd from Arrhenius), the
conversion follows
    d(alpha)/dt = [kp/sqrt(kt)](T) sqrt(f kd [I]) (1 - alpha)(1 + A_g alpha)
and releases heat (adiabatic rise computed from porosity, monomer content and
solid heat capacity) relaxing to the setpoint with time constant tau_h.
Initiator decomposition produces an effective dissolved-gas field (same
transport as acetone, faster by gas_D_factor).

Bubble criterion at every cell and time step:
    R = (gamma x_acetone p*acetone(T) + c_gas / S_gas) / P_amb  > 1
A first exceedance after alpha >= alpha_trap is flagged "trapped".

All numbers flagged as estimates in the CSV sources are placeholders. Use the
output for relative ranking until calibrated against your own data.

Usage
-----
  python3 screen.py --selftest
  python3 screen.py --config screen_config.json --out screen_results
"""
import argparse
import csv
import itertools
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import solve_banded

R_GAS = 8.314
M_ACETONE, RHO_ACETONE = 58.08, 0.791
V_ACETONE = M_ACETONE / RHO_ACETONE            # mL/mol
TREF_KIN_K = 343.15                            # Kpt70 reference, 70 C


# ----------------------------------------------------------------- properties
def p_sat_acetone_kpa(T_c):
    """Antoine fit (valid about -13..55 C; mildly extrapolated above)."""
    return 10.0 ** (7.02447 - 1161.0 / (224.0 + T_c)) * 0.133322


def x_of_phi(phi, Vm):
    a = phi / V_ACETONE
    h = (1.0 - phi) / Vm
    return a / (a + h)


def phi_of_x(x, Vm):
    return x * V_ACETONE / (x * V_ACETONE + (1.0 - x) * Vm)


def acetone_floor(P_kpa, T_c, gamma, Vm):
    x = min(1.0, P_kpa / (gamma * p_sat_acetone_kpa(T_c)))
    return x, phi_of_x(x, Vm)


def apparent_diffusivity(D_free, K, eps, r_um):
    """D_a = D_free / tau with 1/tau = 8 K / (eps r^2). Returns (D_a, tau, warn)."""
    r = r_um * 1e-6
    inv_tau = 8.0 * K / (eps * r * r)
    warn = inv_tau > 1.0
    inv_tau = min(inv_tau, 1.0)
    return D_free * inv_tau, 1.0 / inv_tau, warn


# --------------------------------------------------------------------- solver
def _implicit_1d(u, lam, dirichlet0, us):
    """Backward-Euler step of du/dt = D u_xx along axis 0 (cell-centred grid).

    Row 0 is the open face (Dirichlet value us, or no-flux if dirichlet0 is
    False); the last row is a no-flux mid-plane. lam = D dt / h^2.
    """
    N = u.shape[0]
    ab = np.zeros((3, N))
    ab[1, :] = 1.0 + 2.0 * lam
    ab[0, 1:] = -lam
    ab[2, :-1] = -lam
    ab[1, -1] = 1.0 + lam
    rhs = u.copy()
    if dirichlet0:
        ab[1, 0] = 1.0 + 3.0 * lam
        rhs[0, :] += 2.0 * lam * us
    else:
        ab[1, 0] = 1.0 + lam
    return solve_banded((1, 1), ab, rhs)


def diffuse(u, DL, DT, dt, dx, dz, dirichlet, us):
    """Strang-split implicit step; u[x, z], x along grain, z across thickness."""
    u = _implicit_1d(u, DL * dt / 2.0 / dx**2, dirichlet, us)
    u = _implicit_1d(u.T, DT * dt / dz**2, dirichlet, us).T
    u = _implicit_1d(u, DL * dt / 2.0 / dx**2, dirichlet, us)
    return u


# ------------------------------------------------------------------ one case
def parse_schedule(s):
    pts = [tuple(float(v) for v in p.split(":")) for p in s.split(",")]
    t = np.array([p[0] * 60.0 for p in pts])
    T = np.array([p[1] for p in pts])
    if np.any(np.diff(t) < 0):
        raise ValueError("schedule times must be increasing: " + s)
    return t, T


def geometry(tpl, mon, grid):
    """Derived transport parameters and grid for one template/monomer pair."""
    eps = tpl["porosity"]
    DL0, tauL, wL = apparent_diffusivity(mon["D_free_m2_s"], tpl["K_L_m2"], eps, tpl["r_L_um"])
    DT0, tauT, wT = apparent_diffusivity(mon["D_free_m2_s"], tpl["K_T_m2"], eps, tpl["r_T_um"])
    warns = []
    if wL:
        warns.append("tau_L<1 capped")
    if wT:
        warns.append("tau_T<1 capped")
    Lx, Lz = 0.5e-3 * tpl["length_mm"], 0.5e-3 * tpl["thickness_mm"]
    Nx, Nz = grid["Nx"], grid["Nz"]
    return dict(Vm=mon["M_g_mol"] / mon["rho_g_mL"], eps=eps, DL0=DL0, DT0=DT0,
                tauL=tauL, tauT=tauT, warns=warns, Nx=Nx, Nz=Nz,
                dx=Lx / Nx, dz=Lz / Nz)


def infiltrate(g, pr, snap_hours, target=None, initial_phi=None):
    """Vacuum infiltration from pure acetone.

    Returns (snapshots {hours: phi}, t_target [s] or None, floor phi_vac).
    target (volume fraction) is optional; without it only snapshots are taken.
    """
    Vm, DL0, DT0, dx, dz = g["Vm"], g["DL0"], g["DT0"], g["dx"], g["dz"]
    _, phi_vac = acetone_floor(pr["P_vac_kpa"], pr["T_inf_c"], pr["gamma"], Vm)
    snaps_t = sorted(set(h * 3600.0 for h in snap_hours))
    t_max = max(pr["t_max_hours"] * 3600.0, snaps_t[-1])
    unreachable = target is None or target <= phi_vac * 1.0001
    dt = float(np.clip(0.05 * min(dz * dz / DT0, dx * dx / DL0), 1.0, 60.0))
    if initial_phi is None:
        initial_phi = pr.get("initial_acetone_vol_fraction", 1.0)
    if not 0.0 <= float(initial_phi) <= 1.0:
        raise ValueError("initial acetone volume fraction must be between 0 and 1")
    phi = np.full((g["Nx"], g["Nz"]), float(initial_phi))
    t, t_target, k, snaps = 0.0, None, 0, {}
    while t < t_max - 1e-9:
        step = min(dt, snaps_t[k] - t) if k < len(snaps_t) else dt
        phi = diffuse(phi, DL0, DT0, step, dx, dz, True, phi_vac)
        t += step
        if t_target is None and not unreachable and phi[-1, -1] <= target:
            t_target = t
        while k < len(snaps_t) and t >= snaps_t[k] - 1e-9:
            snaps[snaps_t[k] / 3600.0] = phi.copy()
            k += 1
        if k >= len(snaps_t) and (t_target is not None or unreachable):
            break
    return snaps, t_target, phi_vac


def cure(tpl, mon, ini, g, pr, phi0, wt_pct, schedule, alpha_stop=None,
         stop_on_bubble=False):
    """Thermal cure from the infiltrated state phi0.

    alpha_stop      end the run (process complete) when conversion reaches it
    stop_on_bubble  end the run at the first R > 1 (fast rejection in searches)
    pr["dt_hold_s"] (optional) allows longer steps when T sits on the setpoint.
    """
    Vm, eps = g["Vm"], g["eps"]
    DL0, DT0, dx, dz = g["DL0"], g["DT0"], g["dx"], g["dz"]
    phi = phi0.copy()
    st, sT = parse_schedule(schedule)
    t_end = st[-1]
    Tref_k = pr["T_inf_c"] + 273.15
    gamma, P_amb = pr["gamma"], pr["P_amb_kpa"]
    S = mon["S_gas_mol_L_kPa"] * ini.get("gas_S_factor", 1.0)
    sealed = pr["sealed"]
    E_D, b_D = pr["E_D_J_mol"], pr["b_D"]
    tau_h = tpl["tau_h_s"] if isinstance(tpl.get("tau_h_s"), float) else pr["tau_h_s"]
    gD, gB = pr["gas_D_factor"], pr["gas_b_fraction"]
    dt_hold = pr.get("dt_hold_s")

    I0 = wt_pct / 100.0 * mon["rho_g_mL"] * 1000.0 / ini["M_g_mol"]          # mol/L
    heat = (eps * (1.0 - phi.mean()) * (mon["rho_g_mL"] * 1e6 / mon["M_g_mol"])
            * mon["dHp_kJ_mol"] * 1e3)                                       # J/m3
    cap = (eps * mon["rho_g_mL"] * 1e6 * mon["cp_J_g_K"]
           + (1.0 - eps) * tpl["solid_rho_g_cm3"] * 1e6 * tpl["solid_cp_J_g_K"])
    dT_ad = heat / cap

    gas = np.full_like(phi, pr["p_air0_kpa"] * S)
    gas_surf = pr["gas_surface_kpa"] * S
    T, alpha, I, t = float(sT[0]), 0.0, I0, 0.0
    # Evaluate bubble risk also at the initial cure state.
    Rf = (gamma * x_of_phi(phi, Vm) * p_sat_acetone_kpa(T) + gas / S) / P_amb
    peak_R, peak_t = float(Rf.max()), 0.0
    first, gel_t, T_peak, t_done = None, None, T, None
    if peak_R > 1.0:
        i, j = np.unravel_index(int(np.argmax(Rf)), Rf.shape)
        first = dict(t=0.0, T=T, alpha=alpha, x_mm=(i + 0.5) * dx * 1e3,
                     z_mm=(j + 0.5) * dz * 1e3, trapped=False)
        if stop_on_bubble:
            return dict(first=first, peak_R=peak_R, peak_t=peak_t, gel_t=None,
                        gel_phi=(float("nan"), float("nan")), T_peak=T_peak,
                        t_done=None, alpha=alpha, I_frac=1.0, phi=phi)
    gel_phi = (float("nan"), float("nan"))

    while t < t_end - 1e-9:
        TK = T + 273.15
        arr = math.exp(-E_D / R_GAS * (1.0 / TK - 1.0 / Tref_k))
        fD = arr * math.exp(-b_D * alpha)
        fG = arr * math.exp(-b_D * gB * alpha)
        kd = math.exp(ini["lnA"] - ini["Ea_kJ_mol"] * 1e3 / (R_GAS * TK))
        Kpt = mon["Kpt70"] * math.exp(-mon["E_pt_kJ_mol"] * 1e3 / R_GAS * (1.0 / TK - 1.0 / TREF_KIN_K))
        dadt = Kpt * math.sqrt(max(ini["f"] * kd * I, 0.0)) * (1.0 - alpha) * (1.0 + mon["A_g"] * alpha)
        Tset = float(np.interp(t, st, sT))

        dt = min(30.0, tau_h / 5.0, t_end - t)
        if (dt_hold is not None and abs(Tset - T) < 0.3
                and abs(float(np.interp(t + dt_hold, st, sT)) - Tset) < 0.3
                and dT_ad * dadt * tau_h < 0.3):
            dt = min(dt_hold, t_end - t)
        if dadt > 0:
            dt = min(dt, 0.02 / dadt, 2.0 / (max(dT_ad, 1e-9) * dadt))
        dt = min(dt, t_end - t)
        if dt <= 1e-12:
            raise RuntimeError("Cure time step became non-positive")

        phi = diffuse(phi, DL0 * fD, DT0 * fD, dt, dx, dz, not sealed, pr["phi_surf_cure"])
        gas = diffuse(gas, gD * DL0 * fG, gD * DT0 * fG, dt, dx, dz, not sealed, gas_surf)
        I_new = I * math.exp(-kd * dt)
        gas = gas + ini["gas_yield"] * (I - I_new)
        I = I_new

        T += dt * ((Tset - T) / tau_h + dT_ad * dadt)
        alpha = min(1.0, alpha + dt * dadt)
        t += dt
        T_peak = max(T_peak, T)
        if gel_t is None and alpha >= pr["alpha_trap"]:
            gel_t = t
            gel_phi = (float(phi[-1, -1]), float(phi.mean()))

        Rf = (gamma * x_of_phi(phi, Vm) * p_sat_acetone_kpa(T) + gas / S) / P_amb
        Rv = float(Rf.max())
        if Rv > peak_R:
            peak_R, peak_t = Rv, t
        if first is None and Rv > 1.0:
            i, j = np.unravel_index(int(np.argmax(Rf)), Rf.shape)
            first = dict(t=t, T=T, alpha=alpha, x_mm=(i + 0.5) * dx * 1e3,
                         z_mm=(j + 0.5) * dz * 1e3, trapped=alpha >= pr["alpha_trap"])
            if stop_on_bubble:
                break
        if alpha_stop is not None and alpha >= alpha_stop:
            t_done = t
            break

    return dict(first=first, peak_R=peak_R, peak_t=peak_t, gel_t=gel_t,
                T_peak=T_peak, alpha=alpha, I_frac=I / I0, phi=phi,
                t_done=t_done, t_final=t, dT_ad=dT_ad,
                gel_centre=gel_phi[0], gel_mean=gel_phi[1])


def run_case(job):
    tpl, mon, ini, pr, grid = (job[k] for k in ("tpl", "mon", "ini", "proc", "grid"))
    g = geometry(tpl, mon, grid)
    target = pr["target_acetone_vol_pct"] / 100.0
    snaps, t_target, phi_vac = infiltrate(g, pr, [job["inf_hours"]], target)
    phi0 = snaps[job["inf_hours"]]
    inf_centre, inf_mean = phi0[-1, -1], phi0.mean()
    c = cure(tpl, mon, ini, g, pr, phi0, job["wt_pct"], job["schedule"])
    first, phi = c["first"], c["phi"]

    if first is None:
        status = "OK"
    else:
        status = "BUBBLES (trapped)" if first["trapped"] else "BUBBLES (can escape)"

    return dict(
        template=tpl["name"], monomer=mon["name"], initiator=ini["name"],
        wt_pct=job["wt_pct"], P_vac_kpa=pr["P_vac_kpa"], inf_hours=job["inf_hours"],
        schedule=job["sched_name"],
        tau_L=g["tauL"], tau_T=g["tauT"], D_L=g["DL0"], D_T=g["DT0"],
        floor_pct=100 * phi_vac,
        t_target_h=(t_target / 3600.0 if t_target is not None else float("nan")),
        acetone_after_inf_centre_pct=100 * inf_centre,
        acetone_after_inf_mean_pct=100 * inf_mean,
        dT_ad=c["dT_ad"], T_peak=c["T_peak"],
        gel_min=(c["gel_t"] / 60.0 if c["gel_t"] is not None else float("nan")),
        alpha_end=c["alpha"], initiator_left_pct=100 * c["I_frac"],
        peak_R=c["peak_R"], peak_R_min=c["peak_t"] / 60.0,
        first_bubble_min=(first["t"] / 60.0 if first else float("nan")),
        first_T=(first["T"] if first else float("nan")),
        first_alpha=(first["alpha"] if first else float("nan")),
        acetone_end_centre_pct=100 * phi[-1, -1], acetone_end_mean_pct=100 * phi.mean(),
        status=status, warnings=";".join(g["warns"]),
    )


# ------------------------------------------------------------------ IO / main
def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            k = k.strip()
            v = (v or "").strip()
            try:
                d[k] = float(v)
            except ValueError:
                d[k] = v
        out.append(d)
    return out


def build_jobs(cfg, base):
    def load(key):
        rows = read_csv(os.path.join(base, cfg[key]))
        sel = cfg.get("select", {}).get(key, [])
        return [r for r in rows if not sel or r["name"] in sel]

    tpls, mons, inis = load("templates"), load("monomers"), load("initiators")
    for t in tpls:
        t.setdefault("solid_rho_g_cm3", 1.5)
        t.setdefault("solid_cp_J_g_K", 1.7)
        for k in ("solid_rho_g_cm3", "solid_cp_J_g_K"):
            if not isinstance(t[k], float):
                t[k] = 1.5 if k == "solid_rho_g_cm3" else 1.7
    pr = cfg["process"]
    jobs = []
    for tpl, mon, ini, P, ih, w, (sn, sch) in itertools.product(
            tpls, mons, inis, pr["P_vac_kpa"], pr["inf_hours"],
            pr["initiator_wt_pct"], pr["schedules"].items()):
        p = dict(pr)
        p["P_vac_kpa"] = P
        jobs.append(dict(tpl=tpl, mon=mon, ini=ini, proc=p, grid=cfg["grid"],
                         inf_hours=ih, wt_pct=w, sched_name=sn, schedule=sch))
    return jobs


STATUS_ORDER = {"OK": 0, "BUBBLES (can escape)": 1, "BUBBLES (trapped)": 2}


def print_ranked(res, top):
    res = sorted(res, key=lambda r: (STATUS_ORDER[r["status"]], r["peak_R"]))
    cols = [("rank", 4), ("template", 24), ("monomer", 7), ("initiator", 9),
            ("wt%", 5), ("P_vac", 6), ("schedule", 19), ("t_tgt_h", 8),
            ("acet_end%", 10), ("peak_R", 7), ("status", 20)]
    print("".join(f"{c:<{w}}" for c, w in cols))
    for i, r in enumerate(res[:top], 1):
        tt = "n/r" if math.isnan(r["t_target_h"]) else f"{r['t_target_h']:.1f}"
        vals = [i, r["template"], r["monomer"], r["initiator"], f"{r['wt_pct']:g}",
                f"{r['P_vac_kpa']:g}", r["schedule"], tt,
                f"{r['acetone_end_centre_pct']:.1f}", f"{r['peak_R']:.2f}", r["status"]]
        print("".join(f"{str(v):<{w}}" for v, (c, w) in zip(vals, cols)))
    n_ok = sum(r["status"] == "OK" for r in res)
    print(f"\n{n_ok} of {len(res)} cases predicted bubble-free.  "
          "(t_tgt_h: hours for the plate centre to reach the target acetone level; "
          "n/r = not reached.)")
    return res


def heatmap(res, cfg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    pr = cfg["process"]
    P0, ih0, w0 = pr["P_vac_kpa"][0], pr["inf_hours"][0], pr["initiator_wt_pct"][0]
    sub = [r for r in res if r["P_vac_kpa"] == P0 and r["inf_hours"] == ih0
           and r["wt_pct"] == w0]
    templates = list(dict.fromkeys(r["template"] for r in sub))
    cols = list(dict.fromkeys((r["monomer"], r["initiator"]) for r in sub))
    scheds = list(dict.fromkeys(r["schedule"] for r in sub))
    ink, ink2, bg = "#0b0b0b", "#52514e", "#fcfcfb"
    cmap = LinearSegmentedColormap.from_list("r", ["#e8f1fc", "#2a78d6"])
    orange = "#eb6834"

    fig, axes = plt.subplots(1, len(scheds), figsize=(4.2 + 3.4 * len(cols) * len(scheds) / 2, 0.9 + 0.7 * len(templates) + 1.4),
                             squeeze=False, facecolor=bg)
    for ax, sname in zip(axes[0], scheds):
        ax.set_facecolor(bg)
        for i, tn in enumerate(templates):
            for j, (mn, inn) in enumerate(cols):
                m = [r for r in sub if r["template"] == tn and r["monomer"] == mn
                     and r["initiator"] == inn and r["schedule"] == sname]
                if not m:
                    continue
                r = m[0]
                hot = r["peak_R"] >= 1.0
                face = orange if hot else cmap(min(r["peak_R"], 1.0))
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=face,
                                           edgecolor=bg, lw=2))
                txt = f"{r['peak_R']:.2f}" + ("\ntrapped" if r["status"].endswith("(trapped)") else "")
                dark = hot or r["peak_R"] > 0.7
                ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=9,
                        color="white" if dark else ink)
        ax.set_xlim(0, len(cols))
        ax.set_ylim(len(templates), 0)
        ax.set_xticks([j + 0.5 for j in range(len(cols))])
        ax.set_xticklabels([f"{m}\n{n}" for m, n in cols], fontsize=9, color=ink2)
        ax.set_yticks([i + 0.5 for i in range(len(templates))])
        ax.set_yticklabels(templates if ax is axes[0][0] else [], fontsize=9, color=ink2)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(sname, fontsize=10, color=ink, loc="left")
    fig.suptitle(f"Peak bubble ratio R (orange = bubbles predicted)   "
                 f"P_vac {P0:g} kPa, {ih0:g} h, {w0:g} wt% initiator",
                 fontsize=11, color=ink, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=bg)


def write_results(res, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        for r in res:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


# ------------------------------------------------------------------- selftest
def _slab_analytic(D, t, half, phi_s=0.0, nterms=200):
    n = np.arange(nterms)
    k = 2 * n + 1
    e = np.exp(-(k**2) * np.pi**2 * D * t / (4.0 * half**2))
    mean_u = (8.0 / np.pi**2) * np.sum(e / k**2)
    cen_u = (4.0 / np.pi) * np.sum(((-1.0) ** n) / k * e)
    return phi_s + (1 - phi_s) * mean_u, phi_s + (1 - phi_s) * cen_u


def selftest():
    ok = True
    print("1) implicit solver vs analytic slab (D_L = 0, through-thickness only)")
    for Nz in (12, 24):
        Lz, DT, t_end, dt = 0.5e-3, 2e-11, 3 * 3600.0, 12.0
        dz = Lz / Nz
        u = np.ones((4, Nz))
        for _ in range(int(t_end / dt)):
            u = diffuse(u, 0.0, DT, dt, 1.0, dz, True, 0.0)
        ma, ca = _slab_analytic(DT, t_end, Lz)
        err = max(abs(u.mean() - ma), abs(u[-1, -1] - ca))
        ok &= err < 0.01
        print(f"   Nz={Nz:>2}: mean {u.mean():.4f} (exact {ma:.4f}), "
              f"centre {u[-1,-1]:.4f} (exact {ca:.4f})  max err {err:.4f}")

    print("2) reproduces the earlier explicit 2D result "
          "(5 kPa, 3 h, D_L 5e-10, D_T 2e-11: centre 26.4 %, mean 19.9 %)")
    Vm = 130.14 / 1.07
    _, phi_s = acetone_floor(5.0, 20.0, 1.0, Vm)
    Nx, Nz, dt = 50, 20, 12.0
    dx, dz = 12.5e-3 / Nx, 0.5e-3 / Nz
    u = np.ones((Nx, Nz))
    for _ in range(int(3 * 3600 / dt)):
        u = diffuse(u, 5e-10, 2e-11, dt, dx, dz, True, phi_s)
    print(f"   centre {100*u[-1,-1]:.1f} %, mean {100*u.mean():.1f} %")
    ok &= abs(100 * u[-1, -1] - 26.4) < 0.7 and abs(100 * u.mean() - 19.9) < 0.7

    print("3) sealed plate conserves acetone")
    rng = np.random.default_rng(0)
    u = rng.random((30, 12))
    m0 = u.mean()
    for _ in range(200):
        u = diffuse(u, 1e-9, 1e-10, 20.0, 4e-4, 4e-5, False, 0.0)
    print(f"   mean before {m0:.10f}, after {u.mean():.10f}")
    ok &= abs(u.mean() - m0) < 1e-10

    print("4) initiator half-lives from the CSV kinetics (should be ~10 h at the quoted temperature)")
    here = os.path.dirname(os.path.abspath(__file__))
    for r in read_csv(os.path.join(here, "initiators.csv")):
        T10 = {"BPO": 73.0, "AIBN": 65.0, "V-601": 66.0, "V-65": 51.0}.get(r["name"])
        if T10 is None:
            continue
        kd = math.exp(r["lnA"] - r["Ea_kJ_mol"] * 1e3 / (R_GAS * (T10 + 273.15)))
        th = math.log(2) / kd / 3600.0
        print(f"   {r['name']:<6} t1/2 at {T10:.0f} C = {th:.1f} h")
        ok &= 9.0 < th < 11.0
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="screen_config.json")
    ap.add_argument("--out", default="screen_results")
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (0 = all cores)")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)

    base = os.path.dirname(os.path.abspath(a.config))
    with open(a.config) as f:
        cfg = json.load(f)
    jobs = build_jobs(cfg, base)
    print(f"{len(jobs)} cases")
    n = a.jobs or os.cpu_count() or 1
    if n > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=n) as ex:
            res = list(ex.map(run_case, jobs, chunksize=1))
    else:
        res = [run_case(j) for j in jobs]
    write_results(res, a.out + ".csv")
    ranked = print_ranked(res, a.top)
    heatmap(res, cfg, a.out + "_heatmap.png")
    print(f"wrote {a.out}.csv and {a.out}_heatmap.png")
    warned = {r["template"] for r in res if r["warnings"]}
    if warned:
        print("WARNING: K, r and porosity are inconsistent (tau < 1) for:", ", ".join(sorted(warned)))


if __name__ == "__main__":
    main()
