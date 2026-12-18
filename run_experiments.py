"""
Run comprehensive validation experiments for Valence-Aware Safety-Filtered DeePC
(VA-SF-DeePC) on the 2D sensor-driven Pac-Man problem:

1. Numerical verification of Willems' Fundamental Lemma & Hankel rank condition.
2. Experiment 1: Tabula-Rasa Learning (unknown coupled inertial-skewed dynamics
   AND unknown color valences learned live from scratch via RLS + DeePC).
3. Experiment 2: 10-Arena Random Benchmark comparing:
   - Proposed VA-SF-DeePC (Safe PE + Convex Half-Space LQ-DeePC)
   - Ablation: Uncompensated Geodesic PD (same sensor map, no DeePC)
   - Baseline: Reactive APF (memoryless potential field on raycasts)
4. Generates publication-quality multi-panel diagnostic figure in results/.
"""

from __future__ import annotations
import os
import time
import json
import numpy as np

from pacman_env import Pacman2DEnv, EnvConfig, COLOR_GREEN, COLOR_RED, COLOR_WALL
from deepc_controller import (
    SafetyFilteredDeePCController,
    DeePCConfig,
    ReactiveAPFController,
    UncompensatedGeodesicPDController,
)


def run_episode(
    env: Pacman2DEnv,
    controller,
    max_steps: int = 800,
    record_trace: bool = False,
) -> dict:
    obs = env.observe(score_delta=0.0)
    trace = {
        "pos": [obs["pos"].copy()],
        "score": [env.score],
        "green_rem": [len(env.green_fruits)],
        "phase": [],
        "theta_hat": [],
        "solve_ms": [],
        "snapshot": None,
        "initial_green": [g.copy() for g in env.green_fruits],
        "initial_red": [r.copy() for r in env.red_fruits],
        "walls": env.walls.copy(),
    }

    t_start = time.perf_counter()
    for step in range(max_steps):
        t0 = time.perf_counter()
        u = controller.compute_action(obs)
        solve_ms = (time.perf_counter() - t0) * 1000.0

        obs, score_delta, done, info = env.step(u)
        controller.record_transition(u, obs)

        if record_trace:
            trace["pos"].append(obs["pos"].copy())
            trace["score"].append(env.score)
            trace["green_rem"].append(len(env.green_fruits))
            trace["solve_ms"].append(solve_ms)
            if isinstance(controller, SafetyFilteredDeePCController):
                trace["phase"].append(controller.phase)
                trace["theta_hat"].append(controller.rls.theta.copy())
                # Capture mid-run snapshot showing raycasts, predicted horizon & barriers
                if (
                    trace["snapshot"] is None
                    and controller.phase == "DeePC_Control"
                    and step > 160
                    and len(controller.last_barriers) >= 2
                ):
                    trace["snapshot"] = {
                        "step": step,
                        "pos": obs["pos"].copy(),
                        "ray_dists": obs["ray_dists"].copy(),
                        "ray_colors": obs["ray_colors"].copy(),
                        "ray_angles": obs["ray_angles"].copy(),
                        "pred_traj": controller.last_pred_traj.copy(),
                        "ref_traj": controller.last_ref_traj.copy(),
                        "barriers": [
                            (q.copy(), n.copy(), dc)
                            for q, n, dc in controller.last_barriers
                        ],
                    }

        if done:
            break

    elapsed = time.perf_counter() - t_start
    total_green = env.cfg.n_green
    result = {
        "green_eaten": env.green_eaten,
        "green_total": total_green,
        "green_pct": 100.0 * env.green_eaten / total_green,
        "red_eaten": env.red_eaten,
        "wall_hits": env.wall_hits,
        "score": env.score,
        "steps": env.steps,
        "completed": len(env.green_fruits) == 0,
        "elapsed_s": elapsed,
        "avg_step_ms": (elapsed * 1000.0) / max(env.steps, 1),
    }
    if isinstance(controller, SafetyFilteredDeePCController):
        result["hankel_built"] = controller.hankel.is_built
        result["hankel_pe_rank"] = controller.hankel.pe_rank
        result["hankel_expected_rank"] = controller.hankel.expected_u_rank
        result["hankel_cols"] = controller.hankel.n_columns
        result["theta_hat"] = controller.rls.theta.tolist()
        if record_trace:
            trace["singular_values_u"] = controller.hankel.singular_values_u.copy()
    if record_trace:
        result["trace"] = trace
    return result


def verify_willems_lemma(env_cfg: EnvConfig) -> dict:
    """
    Verify exactness of Willems' Fundamental Lemma on noise-free trajectories
    of the unknown 4th-order coupled inertial-lag Pac-Man dynamics.
    """
    clean_cfg = EnvConfig(
        **{
            **env_cfg.__dict__,
            "process_noise_std": 0.0,
            "odom_noise_std": 0.0,
            "ray_noise_std": 0.0,
            "n_walls": 0,
            "n_green": 0,
            "n_red": 0,
            "arena_size": 40.0,
        }
    )
    env = Pacman2DEnv(config=clean_cfg, seed=7)
    env.pos = np.array([20.0, 20.0])
    env.prev_pos = env.pos.copy()

    rng = np.random.default_rng(123)
    T_d = 120
    U_d = np.zeros((T_d, 2))
    Y_d = np.zeros((T_d, 2))
    for k in range(T_d):
        u = rng.uniform(-3.0, 3.0, size=2)
        obs, _, _, _ = env.step(u)
        U_d[k] = u
        Y_d[k] = obs["delta_pos"]

    from deepc_controller import BehavioralHankelModel
    T_ini, N = 4, 12
    hm = BehavioralHankelModel(T_ini=T_ini, N=N)
    ok = hm.build_from_segments([(U_d, Y_d)])

    # Generate an independent unseen test trajectory of length T_ini + N
    U_test = rng.uniform(-3.0, 3.0, size=(T_ini + N, 2))
    Y_true = np.zeros((T_ini + N, 2))
    for k in range(T_ini + N):
        obs, _, _, _ = env.step(U_test[k])
        Y_true[k] = obs["delta_pos"]

    u_ini = U_test[:T_ini].reshape(-1)
    u_f = U_test[T_ini:].reshape(-1)
    y_ini = Y_true[:T_ini].reshape(-1)
    y_f_true = Y_true[T_ini:].reshape(-1)

    # Solve behavioral equations in LQ coordinates (zero system matrix knowledge!)
    g1 = np.linalg.solve(hm.L11, u_ini)
    g2 = np.linalg.solve(hm.L22, u_f - hm.L21 @ g1)
    g3 = np.linalg.solve(hm.L33, y_ini - hm.L31 @ g1 - hm.L32 @ g2)
    y_f_pred = hm.L41 @ g1 + hm.L42 @ g2 + hm.L43 @ g3

    max_err = float(np.max(np.abs(y_f_pred - y_f_true)))
    return {
        "hankel_built": ok,
        "pe_rank": hm.pe_rank,
        "expected_rank": hm.expected_u_rank,
        "max_12step_prediction_error": max_err,
    }


def make_diagnostic_figure(
    tabula_res: dict,
    deepc_demo: dict,
    pd_demo: dict,
    apf_demo: dict,
    bench_summary: dict,
    out_path: str,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 10.2), dpi=160)
    fig.patch.set_facecolor("white")

    # -------------------------------------------------------------------------
    # Panel A: 2D Arena Trajectory + Sensor Raycasts + Predicted DeePC Horizon
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    tr = deepc_demo["trace"]
    tr_pd = pd_demo["trace"]
    walls = tr["walls"]
    L = 10.0

    # Draw walls
    for idx, w in enumerate(walls):
        lw = 3.2 if idx < 4 else 4.2
        ax.plot([w[0], w[2]], [w[1], w[3]], color="#334155", linewidth=lw, solid_capstyle="round", zorder=3)

    # Draw initial green and red fruits
    for g in tr["initial_green"]:
        ax.add_patch(Circle((g[0], g[1]), 0.20, facecolor="#22c55e", edgecolor="#15803d", lw=1.0, alpha=0.88, zorder=4))
    for r in tr["initial_red"]:
        ax.add_patch(Circle((r[0], r[1]), 0.20, facecolor="#ef4444", edgecolor="#991b1b", lw=1.0, alpha=0.92, zorder=4))

    # Draw Uncompensated PD path (faded dashed orange) and VA-SF-DeePC path (crisp blue)
    pd_pos = np.asarray(tr_pd["pos"])
    dp_pos = np.asarray(tr["pos"])
    ax.plot(pd_pos[:, 0], pd_pos[:, 1], color="#f97316", ls="--", lw=1.2, alpha=0.55, label="Geodesic PD (No DeePC)", zorder=2)
    ax.plot(dp_pos[:, 0], dp_pos[:, 1], color="#2563eb", lw=1.9, alpha=0.90, label="VA-SF-DeePC (Learned)", zorder=5)
    ax.scatter(dp_pos[0, 0], dp_pos[0, 1], color="#0f172a", marker="s", s=36, zorder=6, label="Start")

    # Overlay mid-run sensor raycasts & predicted N-step DeePC horizon
    snap = tr["snapshot"]
    if snap is not None:
        sp = snap["pos"]
        c_map = {0: "#cbd5e1", 1: "#16a34a", 2: "#dc2626", 3: "#64748b"}
        for d, c, ang in zip(snap["ray_dists"], snap["ray_colors"], snap["ray_angles"]):
            end = sp + d * np.array([np.cos(ang), np.sin(ang)])
            ax.plot([sp[0], end[0]], [sp[1], end[1]], color=c_map[int(c)], lw=0.65, alpha=0.45, zorder=2)
        pred = snap["pred_traj"]
        ax.plot(pred[:, 0], pred[:, 1], color="#06b6d4", lw=2.6, zorder=7, label="DeePC N-step pred.")
        ax.add_patch(Circle((sp[0], sp[1]), 0.22, facecolor="#facc15", edgecolor="#a16207", lw=1.4, zorder=8))

    ax.set_xlim(-0.2, L + 0.2)
    ax.set_ylim(-0.2, L + 0.2)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(
        f"A. 2D Arena Trajectory (60° Unknown Motor Skew)\n"
        f"VA-SF-DeePC: {deepc_demo['green_eaten']}/{deepc_demo['green_total']} Green, "
        f"{deepc_demo['red_eaten']} Red, {deepc_demo['wall_hits']} Wall Hits"
    )
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # -------------------------------------------------------------------------
    # Panel B: Tabula-Rasa Online RLS Valence Learning (Zero Prior Knowledge)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    th_hist = np.asarray(tabula_res["trace"]["theta_hat"])
    steps_t = np.arange(len(th_hist))
    ax.plot(steps_t, th_hist[:, 0], color="#16a34a", lw=2.2, label=r"$\hat{\theta}_{\mathrm{Green}}$ (True = +10)")
    ax.plot(steps_t, th_hist[:, 1], color="#dc2626", lw=2.2, label=r"$\hat{\theta}_{\mathrm{Red}}$ (True = -15)")
    ax.plot(steps_t, th_hist[:, 2], color="#475569", lw=2.2, label=r"$\hat{\theta}_{\mathrm{Wall}}$ (True = -5)")
    ax.axhline(10.0, color="#16a34a", ls=":", lw=1.0, alpha=0.7)
    ax.axhline(-15.0, color="#dc2626", ls=":", lw=1.0, alpha=0.7)
    ax.axhline(-5.0, color="#475569", ls=":", lw=1.0, alpha=0.7)

    # Mark Phase 1 -> Phase 2 switch
    phases = tabula_res["trace"]["phase"]
    switch_idx = next((i for i, p in enumerate(phases) if p == "DeePC_Control"), None)
    if switch_idx is not None:
        ax.axvline(switch_idx, color="#2563eb", ls="--", lw=1.4, label=f"DeePC Active (step {switch_idx})")
        ax.axvspan(0, switch_idx, color="#dbeafe", alpha=0.35)

    ax.set_xlim(0, min(len(th_hist), 260))
    ax.set_ylim(-18, 13)
    ax.set_xlabel("Control Step t")
    ax.set_ylabel("Identified Valence Weight")
    ax.set_title(
        f"B. Tabula-Rasa RLS Valence ID (No RL)\n"
        f"Final: {tabula_res['green_eaten']}/{tabula_res['green_total']} Green, "
        f"Hankel Rank = {tabula_res['hankel_pe_rank']}/{tabula_res['hankel_expected_rank']}"
    )
    ax.legend(loc="center right", fontsize=8.0, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # -------------------------------------------------------------------------
    # Panel C: Score Evolution on Same Random Arena (DeePC vs PD vs APF)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    ax.plot(deepc_demo["trace"]["score"], color="#2563eb", lw=2.3, label=f"VA-SF-DeePC (Score: {deepc_demo['score']:.0f})")
    ax.plot(pd_demo["trace"]["score"], color="#f97316", lw=1.9, ls="--", label=f"Geodesic PD (Score: {pd_demo['score']:.0f})")
    ax.plot(apf_demo["trace"]["score"], color="#94a3b8", lw=1.7, ls="-.", label=f"Reactive APF (Score: {apf_demo['score']:.0f})")
    ax.axhline(160.0, color="#16a34a", ls=":", lw=1.1, label="Theoretical Max (+160)")
    ax.set_xlabel("Control Step t")
    ax.set_ylabel("Cumulative Score")
    ax.set_title("C. Cumulative Score Trajectory (Single Arena Comparison)")
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # -------------------------------------------------------------------------
    # Panel D: 10-Arena Random Benchmark Summary
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    methods = ["VA-SF-DeePC\n(Proposed)", "Geodesic PD\n(No DeePC)", "Reactive APF\n(Memoryless)"]
    keys = ["deepc", "pd", "apf"]
    green_means = [bench_summary[k]["green_pct_mean"] for k in keys]
    red_means = [bench_summary[k]["red_eaten_mean"] for k in keys]
    wall_means = [bench_summary[k]["wall_hits_mean"] for k in keys]
    score_means = [bench_summary[k]["score_mean"] for k in keys]

    x = np.arange(len(methods))
    w = 0.24
    b1 = ax.bar(x - w, green_means, width=w, color="#22c55e", label="Green Eaten (%)")
    b2 = ax.bar(x, [10.0 * r for r in red_means], width=w, color="#ef4444", label="Red Eaten (×10)")
    b3 = ax.bar(x + w, [10.0 * wh for wh in wall_means], width=w, color="#475569", label="Wall Hits (×10)")

    for rect, val in zip(b1, green_means):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 2, f"{val:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for rect, val in zip(b2, red_means):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 2, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    for rect, val in zip(b3, wall_means):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 2, f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    # Annotate average scores cleanly above bars
    for xi, sc in zip(x, score_means):
        ax.text(
            xi,
            114,
            f"Avg Score:\n{sc:+.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1"),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 152)
    ax.set_ylabel("Percentage / Scaled Penalty Count")
    ax.set_title("D. 10-Arena Random Benchmark (60° Skew + Lag + Inertia)")
    ax.legend(loc="upper center", ncol=3, fontsize=7.6, framealpha=0.95)
    ax.grid(True, axis="y", alpha=0.25)

    plt.tight_layout(pad=1.8)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    env_cfg = EnvConfig(
        arena_size=10.0,
        dt=0.05,
        n_walls=6,
        n_green=16,
        n_red=12,
        n_rays=36,
        max_ray_range=4.5,
        motor_skew_deg=60.0,
        actuator_lag=0.45,
        damping_x=0.87,
        damping_y=0.83,
    )

    print("=== 1. Willems' Fundamental Lemma Verification ===")
    w_check = verify_willems_lemma(env_cfg)
    print(json.dumps(w_check, indent=2))

    print("\n=== 2. Experiment 1: Tabula-Rasa Online Learning (Unknown Physics + Unknown Color Rules) ===")
    env_tr = Pacman2DEnv(config=env_cfg, seed=101)
    ctrl_tr = SafetyFilteredDeePCController(
        arena_size=env_cfg.arena_size,
        cfg=DeePCConfig(learn_valences=True, T_pe=100),
        seed=1,
    )
    tabula_res = run_episode(env_tr, ctrl_tr, max_steps=950, record_trace=True)
    print(
        f"Tabula Rasa -> Green: {tabula_res['green_eaten']}/{tabula_res['green_total']} "
        f"({tabula_res['green_pct']:.1f}%), Red: {tabula_res['red_eaten']}, "
        f"Walls: {tabula_res['wall_hits']}, Score: {tabula_res['score']:.1f}, "
        f"Steps: {tabula_res['steps']}, Learned theta: {[round(x, 2) for x in tabula_res['theta_hat']]}"
    )

    print("\n=== 3. Experiment 2: 10-Arena Random Benchmark (VA-SF-DeePC vs Geodesic PD vs Reactive APF) ===")
    seeds = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    results = {"deepc": [], "pd": [], "apf": []}
    deepc_demo = pd_demo = apf_demo = None

    for idx, s in enumerate(seeds):
        rec = (idx == 0)
        # Proposed VA-SF-DeePC (safe PE excitation + learned Hankel DeePC)
        env_d = Pacman2DEnv(config=env_cfg, seed=s)
        ctrl_d = SafetyFilteredDeePCController(
            arena_size=env_cfg.arena_size,
            cfg=DeePCConfig(learn_valences=False, T_pe=100),
            seed=s + 100,
        )
        res_d = run_episode(env_d, ctrl_d, max_steps=850, record_trace=rec)
        results["deepc"].append(res_d)

        # Ablation: Geodesic PD (same sensor map, no DeePC dynamics learning)
        env_p = Pacman2DEnv(config=env_cfg, seed=s)
        ctrl_p = UncompensatedGeodesicPDController(arena_size=env_cfg.arena_size)
        res_p = run_episode(env_p, ctrl_p, max_steps=850, record_trace=rec)
        results["pd"].append(res_p)

        # Baseline: Reactive APF
        env_a = Pacman2DEnv(config=env_cfg, seed=s)
        ctrl_a = ReactiveAPFController(seed=s + 200)
        res_a = run_episode(env_a, ctrl_a, max_steps=850, record_trace=rec)
        results["apf"].append(res_a)

        if rec:
            deepc_demo, pd_demo, apf_demo = res_d, res_p, res_a

        print(
            f"Seed {s:2d} | "
            f"DeePC: G={res_d['green_eaten']:2d}/16 R={res_d['red_eaten']:2d} W={res_d['wall_hits']:2d} S={res_d['score']:+6.1f} ({res_d['steps']:3d}st) | "
            f"PD: G={res_p['green_eaten']:2d}/16 R={res_p['red_eaten']:2d} W={res_p['wall_hits']:2d} S={res_p['score']:+6.1f} | "
            f"APF: G={res_a['green_eaten']:2d}/16 R={res_a['red_eaten']:2d} W={res_a['wall_hits']:2d} S={res_a['score']:+6.1f}"
        )

    bench_summary = {}
    for k in ("deepc", "pd", "apf"):
        arr = results[k]
        bench_summary[k] = {
            "green_pct_mean": float(np.mean([r["green_pct"] for r in arr])),
            "green_pct_min": float(np.min([r["green_pct"] for r in arr])),
            "completion_rate": float(100.0 * np.mean([r["completed"] for r in arr])),
            "red_eaten_mean": float(np.mean([r["red_eaten"] for r in arr])),
            "wall_hits_mean": float(np.mean([r["wall_hits"] for r in arr])),
            "score_mean": float(np.mean([r["score"] for r in arr])),
            "steps_mean": float(np.mean([r["steps"] for r in arr])),
            "avg_step_ms": float(np.mean([r["avg_step_ms"] for r in arr])),
        }

    print("\n=== Benchmark Summary (10 Random Arenas) ===")
    print(json.dumps(bench_summary, indent=2))

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "benchmark_summary.json"), "w") as f:
        json.dump(
            {
                "willems_verification": w_check,
                "tabula_rasa": {k: v for k, v in tabula_res.items() if k != "trace"},
                "benchmark_summary": bench_summary,
            },
            f,
            indent=2,
        )

    fig_path = os.path.join(out_dir, "deepc_pacman_results.png")
    make_diagnostic_figure(tabula_res, deepc_demo, pd_demo, apf_demo, bench_summary, fig_path)
    print(f"\nSaved diagnostic figure to {fig_path}")


if __name__ == "__main__":
    main()
