"""Run every controller on every scenario; save tables and plots."""
import csv, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .robot import Model, task, friction, TAU_MAX, DT_SIM, DT_CTRL
from .controllers import PID, LQR, MPC, NeuralNet

SCENARIOS = {                  # payload kg, push N*m, sensor noise, speed
    "normal":  dict(payload=0.5),
    "heavy":   dict(payload=4.0),
    "push":    dict(payload=0.5, push=True),
    "noise":   dict(payload=0.5, noise=True),
    "fast":    dict(payload=4.0, speed=6.0),   # pushes motors to their limits
}

def simulate(ctrl, payload=0.5, push=False, noise=False, speed=1.0, seed=1):
    rng = np.random.default_rng(seed)
    plant, kin = Model(), Model()
    t, Qr, Vr, Ar, carry, place_i = task(kin, speed)
    d = plant.d
    d.qpos[:], d.qvel[:] = Qr[0], 0
    ctrl.reset()
    n, sub = len(t), int(round(DT_CTRL / DT_SIM))
    log = {k: np.zeros((n, 6)) for k in ("q", "tau")}
    err, energy, cpu, sat, held = np.zeros(n), 0.0, np.zeros(n), 0, -1
    import mujoco
    for k in range(n):
        if carry[k] != held:
            held = carry[k]
            plant.set_payload(payload if held else 0.0)
        q, qd = d.qpos.copy(), d.qvel.copy()
        log["q"][k] = q
        if noise:
            q = q + rng.normal(0, 0.001, 6); qd = qd + rng.normal(0, 0.02, 6)
        t0 = time.perf_counter()
        cmd = ctrl(k, q, qd, (Qr, Vr, Ar))
        cpu[k] = time.perf_counter() - t0
        tau = np.clip(cmd, -TAU_MAX, TAU_MAX)
        sat += np.any(np.abs(cmd) > TAU_MAX * 1.001)
        log["tau"][k] = tau
        ext = np.zeros(6)
        if push and 0.55*t[-1] <= t[k] < 0.55*t[-1] + 0.2:
            ext[:3] = [40, 40, 20]
        for _ in range(sub):
            d.qfrc_applied[:] = tau - friction(d.qvel) + ext
            mujoco.mj_step(plant.m, d)
            energy += np.abs(tau * d.qvel).sum() * DT_SIM
        err[k] = np.linalg.norm(kin.tool(d.qpos) - kin.tool(Qr[min(k+1, n-1)]))
    mm = err * 1000
    stats = dict(rms_mm=np.sqrt((mm**2).mean()), max_mm=mm.max(), place_mm=mm[place_i],
                 energy_J=energy, cpu_ms=1000*np.median(cpu), saturated_pct=100*sat/n)
    return stats, dict(t=t, err=mm, **log)

def main():
    ctrls = [PID(), LQR(), MPC(), NeuralNet()]
    rows, logs = [], {}
    for scen, cfg in SCENARIOS.items():
        for c in ctrls:
            stats, log = simulate(c, **cfg)
            rows.append(dict(scenario=scen, controller=c.name, **{k: round(float(v), 3) for k, v in stats.items()}))
            logs[scen, c.name] = log
            print(f"{scen:7s} {c.name:16s} " + " ".join(f"{k}={v:.2f}" for k, v in stats.items()), flush=True)
    with open("results/metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

    fig, axes = plt.subplots(len(SCENARIOS), 1, figsize=(10, 14))
    for ax, scen in zip(axes, SCENARIOS):
        for c in ctrls:
            l = logs[scen, c.name]
            ax.semilogy(l["t"], l["err"] + 1e-2, label=c.name, lw=1)
        ax.set(title=scen, ylabel="tool error (mm)"); ax.grid(alpha=.3)
    axes[0].legend(ncol=4); axes[-1].set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig("results/error.png", dpi=110)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    x = np.arange(len(SCENARIOS))
    for ax, key, title in zip(axes, ["rms_mm", "place_mm", "energy_J"],
                              ["RMS error (mm)", "Error at release (mm)", "Energy (J)"]):
        for i, c in enumerate(ctrls):
            ax.bar(x + (i-1.5)*.2, [r[key] for r in rows if r["controller"] == c.name], .2, label=c.name)
        ax.set_xticks(x, SCENARIOS); ax.set_title(title)
        if key != "energy_J": ax.set_yscale("log")
    axes[0].legend(); fig.tight_layout(); fig.savefig("results/summary.png", dpi=110)

class LQRFriction(LQR):
    name = "LQR + friction model"
    def __call__(self, k, q, qd, ref):
        return super().__call__(k, q, qd, ref) + friction(ref[1][k])

def friction_check():
    """How much of the neural net's advantage is just knowing about friction?"""
    with open("results/friction_check.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "rms_mm", "place_mm"])
        for name, cfg in SCENARIOS.items():
            st, _ = simulate(LQRFriction(), **cfg)
            w.writerow([name, round(float(st["rms_mm"]), 2), round(float(st["place_mm"]), 2)])

def ablation():
    """What integral action is worth: repeat the heavy-load test without it."""
    with open("results/no_integral.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["controller", "rms_mm", "place_mm"])
        for c in [LQR(False), MPC(False), NeuralNet(integral=False)]:
            st, _ = simulate(c, **SCENARIOS["heavy"])
            w.writerow([c.name, round(float(st["rms_mm"]), 2), round(float(st["place_mm"]), 2)])

if __name__ == "__main__":
    main()
    ablation()
    friction_check()
