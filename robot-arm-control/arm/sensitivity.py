"""Do the rankings survive different tuning? Writes results/sensitivity.csv."""
import csv
import numpy as np
from . import controllers as C
from .experiments import simulate, SCENARIOS

def pid_scaled(f):
    c = C.PID()
    c.kp, c.ki, c.kd = c.kp*f, c.ki*f, c.kd*f
    return c

def lqr_scaled(f):
    base = C.Q_DIAG.copy()
    C.Q_DIAG = base * f
    try:
        return C.LQR()
    finally:
        C.Q_DIAG = base

def main():
    cases = [(f"PID gains x{f}", pid_scaled(f)) for f in (0.5, 1, 1.5, 2)]
    cases += [(f"LQR weights x{f}", lqr_scaled(f)) for f in (0.3, 1, 3, 10)]
    with open("results/sensitivity.csv", "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["case"] + [f"{s}_rms_mm" for s in SCENARIOS] + [f"{s}_place_mm" for s in SCENARIOS])
        for name, c in cases:
            r = [simulate(c, **cfg)[0] for cfg in SCENARIOS.values()]
            w.writerow([name] + [round(float(x[k]), 2) for k in ("rms_mm", "place_mm") for x in r])

if __name__ == "__main__":
    main()
