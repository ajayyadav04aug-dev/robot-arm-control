"""6-DOF arm (dimensions and masses similar to a UR5e) and pick-and-place task."""
import numpy as np
import mujoco

TAU_MAX = np.array([150, 150, 150, 28, 28, 28], float)   # motor limits, N*m
DAMPING = np.array([4, 4, 3, 1, 1, 0.5])                 # viscous friction
COULOMB = np.array([6, 6, 4, 1.2, 1.2, 0.8])             # dry friction, N*m
DT_SIM, DT_CTRL = 0.001, 0.005

def _link(name, pos, axis, to, r, mass, child=""):
    return (f'<body name="{name}" pos="{pos}"><joint axis="{axis}" armature="0.1"/>'
            f'<geom type="capsule" fromto="0 0 0 {to}" size="{r}" mass="{mass}"/>{child}</body>')

def _xml():
    tool = ('<body name="payload" pos="0 0.1 0"><geom type="sphere" size="0.04" mass="0.001"/></body>'
            '<site name="tool" pos="0 0.1 0"/>')
    w3 = _link("wrist3", "0 0 0.1", "0 1 0", "0 0.08 0", .035, .25, tool)
    w2 = _link("wrist2", "0 0.13 0", "0 0 1", "0 0 0.1", .04, 1.22, w3)
    w1 = _link("wrist1", "0 0 0.39", "0 1 0", "0 0.13 0", .04, 1.22, w2)
    fore = _link("forearm", "0 -0.12 0.425", "0 1 0", "0 0 0.39", .045, 2.33, w1)
    upper = _link("upperarm", "0 0.14 0", "0 1 0", "0 0 0.425", .055, 8.39, fore)
    base = _link("shoulder", "0 0 0.163", "0 0 1", "0 0.14 0", .06, 3.7, upper)
    return (f'<mujoco><option timestep="{DT_SIM}" integrator="implicitfast"/>'
            f'<default><geom contype="0" conaffinity="0"/></default><worldbody>{base}</worldbody></mujoco>')

class Model:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(_xml())
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("tool").id
        self.pid = self.m.body("payload").id

    def set_payload(self, kg):
        kg = max(kg, 0.001)
        self.m.body_mass[self.pid] = kg
        self.m.body_inertia[self.pid] = 0.4 * kg * 0.04**2
        mujoco.mj_setConst(self.m, mujoco.MjData(self.m))

    def mass_and_bias(self, q, qd):
        """M(q) and h(q,qd) = Coriolis + gravity (friction not included)."""
        d = self.d
        d.qpos[:], d.qvel[:] = q, qd
        mujoco.mj_forward(self.m, d)
        M = np.zeros((6, 6))
        mujoco.mj_fullM(self.m, M, d.qM) if hasattr(d, "qM") else mujoco.mj_fullM(self.m, d, M)
        return M, d.qfrc_bias.copy()

    def tool(self, q):
        d = self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.site].copy()

    def ik(self, target, q0):
        """Damped least squares: reach `target` with the tool axis pointing down."""
        q = np.array(q0, float)
        jp, jr = np.zeros((3, 6)), np.zeros((3, 6))
        down = np.array([0, 0, -1.0])
        for _ in range(500):
            p = self.tool(q)
            axis = self.d.site_xmat[self.site].reshape(3, 3)[:, 1]
            err = np.r_[target - p, np.cross(axis, down)]
            if np.linalg.norm(err) < 1e-5:
                return q
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp, jr])
            q += J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
        raise RuntimeError(f"IK failed for {target}")

def friction(qd):
    return DAMPING * qd + COULOMB * np.tanh(qd / 0.05)

def task(model, speed=1.0):
    """Return t, q_ref, qd_ref, qdd_ref, carrying, place_index for pick-and-place."""
    seed = np.array([0, -0.4, 1.6, 0.4, -1.57, 0])
    xyz = {"above_pick": [0.50, -0.20, 0.30], "pick": [0.50, -0.20, 0.12],
           "above_place": [0.30, 0.45, 0.35], "place": [0.30, 0.45, 0.18]}
    q = {}
    for k, v in xyz.items():
        q[k] = model.ik(np.array(v), seed)
    # (goal, duration s, holding a part while moving)
    plan = [("above_pick", 1.5, 0), ("pick", 1.0, 0), ("pick", 0.5, 0), ("above_pick", 1.0, 1),
            ("above_place", 2.0, 1), ("place", 1.0, 1), ("place", 1.0, 1), ("above_place", 1.0, 0)]
    cur, Q, V, A, C = seed, [], [], [], []
    place_i = 0
    for i, (name, T, hold) in enumerate(plan):
        T = T / speed
        n = int(round(T / DT_CTRL))
        s = np.arange(n) / n
        p = 10*s**3 - 15*s**4 + 6*s**5                      # quintic blend
        pd = (30*s**2 - 60*s**3 + 30*s**4) / T
        pdd = (60*s - 180*s**2 + 120*s**3) / T**2
        dq = q[name] - cur
        Q += list(cur + np.outer(p, dq)); V += list(np.outer(pd, dq))
        A += list(np.outer(pdd, dq)); C += [hold] * n
        cur = q[name]
        if i == 6:
            place_i = len(Q) - 1                            # moment of release
    t = np.arange(len(Q)) * DT_CTRL
    return t, np.array(Q), np.array(V), np.array(A), np.array(C), place_i
