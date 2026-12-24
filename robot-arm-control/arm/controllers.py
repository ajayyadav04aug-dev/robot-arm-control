"""PID, LQR, MPC and neural-network controllers. All share one interface."""
import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import solve_discrete_are
from .robot import Model, TAU_MAX, DT_CTRL

# State: [position error, velocity error, integral of position error]; shared by LQR and MPC.
Q_DIAG = np.r_[np.full(6, 3600.0), np.full(6, 40.0), np.full(6, 2e4)]
R_DIAG = np.full(6, 0.01)

def _system(dt, integral):
    I, Z = np.eye(6), np.zeros((6, 6))
    A = np.block([[I, dt*I, Z], [Z, I, Z], [dt*I, Z, I]])
    B = np.vstack([0.5*dt*dt*I, dt*I, Z])
    n = 18 if integral else 12
    return A[:n, :n], B[:n], np.diag(Q_DIAG[:n])

def _lqr(dt, integral):
    A, B, Q = _system(dt, integral)
    R = np.diag(R_DIAG)
    P = solve_discrete_are(A, B, Q, R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A), P

class PID:
    """Independent joint control. Uses no robot model."""
    name = "PID"
    kp = np.array([1800, 2200, 1200, 250, 250, 100.0])
    ki = np.array([1500, 2500, 1200, 200, 200, 60.0])
    kd = np.array([150, 190, 90, 14, 14, 5.0])
    def reset(self):
        self.i = np.zeros(6)
    def __call__(self, k, q, qd, ref):
        Qr, Vr, _ = ref
        e, ed = Qr[k] - q, Vr[k] - qd
        i_new = self.i + e * DT_CTRL
        tau = self.kp*e + self.ki*i_new + self.kd*ed
        self.i = np.where(np.abs(tau) < TAU_MAX, i_new, self.i)   # anti-windup
        return tau

class LQR:
    """Computed torque (cancels nominal dynamics) with LQR error feedback."""
    name = "LQR"
    def __init__(self, integral=True):
        self.model, self.integral = Model(), integral
        self.K, _ = _lqr(DT_CTRL, integral)
    def reset(self):
        self.z = np.zeros(6)
    def __call__(self, k, q, qd, ref):
        Qr, Vr, Ar = ref
        M, h = self.model.mass_and_bias(q, qd)
        e = q - Qr[k]
        x = np.r_[e, qd - Vr[k], self.z][:self.K.shape[1]]
        tau = M @ (Ar[k] - self.K @ x) + h
        if np.all(np.abs(tau) < TAU_MAX):                 # anti-windup
            self.z += e * DT_CTRL
        return tau

class MPC:
    """Same model as LQR, but optimises over a horizon subject to torque limits."""
    name = "MPC"
    N, dt, NC = 40, DT_CTRL, 8        # horizon steps, step size, constrained steps

    def __init__(self, integral=True):
        self.model, self.integral = Model(), integral
        N = self.N
        A, B, Q = _system(self.dt, integral)
        nx = self.nx = len(A)
        _, P = _lqr(self.dt, integral)
        Phi = np.vstack([np.linalg.matrix_power(A, i+1) for i in range(N)])
        Gam = np.zeros((nx*N, 6*N))
        for i in range(N):
            for j in range(i+1):
                Gam[nx*i:nx*i+nx, 6*j:6*j+6] = np.linalg.matrix_power(A, i-j) @ B
        Qb = np.kron(np.eye(N), Q)
        Qb[-nx:, -nx:] = P
        self.H = Gam.T @ Qb @ Gam + np.kron(np.eye(N), np.diag(R_DIAG))
        self.F = Gam.T @ Qb @ Phi
        rows = np.repeat(np.arange(6*self.NC), 6)
        cols = np.concatenate([np.tile(np.arange(6*i, 6*i+6), 6) for i in range(self.NC)])
        Ac = sparse.csc_matrix((np.arange(1, len(rows)+1), (rows, cols)), shape=(6*self.NC, 6*N))
        self.order = Ac.data.astype(int) - 1      # maps row-major blocks to CSC order
        self.Ac = Ac.astype(float)

    def reset(self):
        self.z = np.zeros(6)
        self.solver = osqp.OSQP()
        self.solver.setup(sparse.csc_matrix(np.triu(self.H)), np.zeros(6*self.N), self.Ac,
                          -np.ones(6*self.NC)*1e9, np.ones(6*self.NC)*1e9,
                          verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=2000)

    def __call__(self, k, q, qd, ref):
        Qr, Vr, Ar = ref
        M, h = self.model.mass_and_bias(q, qd)
        e = q - Qr[k]
        x = np.r_[e, qd - Vr[k], self.z][:self.nx]
        step = int(round(self.dt / DT_CTRL))
        lo, up = [], []
        for i in range(self.NC):
            ff = M @ Ar[min(k + i*step, len(Ar)-1)] + h
            lo.append(-TAU_MAX - ff); up.append(TAU_MAX - ff)
        Ax = np.tile(M.ravel(), self.NC)[self.order]
        self.solver.update(q=self.F @ x, l=np.concatenate(lo), u=np.concatenate(up), Ax=Ax)
        res = self.solver.solve()
        u = res.x[:6] if res.x[0] is not None else np.zeros(6)
        tau = M @ (Ar[k] + u) + h
        if np.all(np.abs(tau) < TAU_MAX - 0.5):
            self.z += e * DT_CTRL
        return tau

class NeuralNet:
    """Learned inverse dynamics (feed-forward) plus PD feedback."""
    name = "AI (neural net)"
    kp = np.array([1800, 2200, 1200, 250, 250, 100.0])
    kd = np.array([150, 190, 90, 14, 14, 5.0])
    def __init__(self, path="results/model.npz", integral=True):
        self.ki = PID.ki * integral
        z = np.load(path)
        self.W = [z[f"W{i}"] for i in range(3)]
        self.b = [z[f"b{i}"] for i in range(3)]
        self.xm, self.xs, self.ym, self.ys = z["xm"], z["xs"], z["ym"], z["ys"]
    def reset(self):
        self.i = np.zeros(6)
    def predict(self, q, qd, qdd):
        a = (np.r_[np.sin(q), np.cos(q), qd, qdd] - self.xm) / self.xs
        for W, b in zip(self.W[:-1], self.b[:-1]):
            a = np.tanh(a @ W + b)
        return (a @ self.W[-1] + self.b[-1]) * self.ys + self.ym
    def __call__(self, k, q, qd, ref):
        Qr, Vr, Ar = ref
        e = Qr[k] - q
        i_new = self.i + e * DT_CTRL
        tau = self.predict(Qr[k], Vr[k], Ar[k]) + self.kp*e + self.ki*i_new + self.kd*(Vr[k]-qd)
        self.i = np.where(np.abs(tau) < TAU_MAX, i_new, self.i)
        return tau
