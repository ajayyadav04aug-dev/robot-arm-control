"""Train the neural network on data logged from the simulated robot."""
import numpy as np
from .robot import Model, friction, task

def make_data(n, rng):
    model = Model()
    _, Qr, Vr, Ar, _, _ = task(model)
    X, Y = np.zeros((n, 24)), np.zeros((n, 6))
    for i in range(n):
        j = rng.integers(len(Qr))                     # states around the work cell
        q = Qr[j] + rng.normal(0, 0.35, 6)
        qd = Vr[j] + rng.normal(0, 0.4, 6)
        qdd = Ar[j] + rng.normal(0, 1.5, 6)
        M, h = model.mass_and_bias(q, qd)
        X[i] = np.r_[np.sin(q), np.cos(q), qd, qdd]
        Y[i] = M @ qdd + h + friction(qd) + rng.normal(0, 0.2, 6)
    return X, Y

def train(X, Y, rng, hidden=128, epochs=120, batch=256, lr=3e-3):
    xm, xs, ym, ys = X.mean(0), X.std(0)+1e-8, Y.mean(0), Y.std(0)+1e-8
    X, Y = (X-xm)/xs, (Y-ym)/ys
    sizes = [24, hidden, hidden, 6]
    P = [rng.normal(0, 1/np.sqrt(a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    P += [np.zeros(b) for b in sizes[1:]]
    m, v, t = [0*p for p in P], [0*p for p in P], 0
    for ep in range(epochs):
        rate = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
        order = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            idx = order[s:s+batch]
            x, y = X[idx], Y[idx]
            h1 = np.tanh(x @ P[0] + P[3]); h2 = np.tanh(h1 @ P[1] + P[4])
            d3 = 2 * (h2 @ P[2] + P[5] - y) / y.size
            d2 = d3 @ P[2].T * (1 - h2**2)
            d1 = d2 @ P[1].T * (1 - h1**2)
            G = [x.T @ d1, h1.T @ d2, h2.T @ d3, d1.sum(0), d2.sum(0), d3.sum(0)]
            t += 1
            for k, g in enumerate(G):
                m[k] = 0.9*m[k] + 0.1*g; v[k] = 0.999*v[k] + 0.001*g*g
                P[k] -= rate * (m[k]/(1-0.9**t)) / (np.sqrt(v[k]/(1-0.999**t)) + 1e-8)
    out = {f"W{i}": P[i] for i in range(3)} | {f"b{i}": P[3+i] for i in range(3)}
    return out | dict(xm=xm, xs=xs, ym=ym, ys=ys)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X, Y = make_data(70000, rng)
    w = train(X[:60000], Y[:60000], rng)
    np.savez("results/model.npz", **w)
    from .controllers import NeuralNet
    net = NeuralNet()
    a = (X[60000:] - w["xm"]) / w["xs"]
    for i in range(2):
        a = np.tanh(a @ w[f"W{i}"] + w[f"b{i}"])
    pred = (a @ w["W2"] + w["b2"]) * w["ys"] + w["ym"]
    rmse = np.sqrt(((pred - Y[60000:])**2).mean(0))
    print("Held-out torque RMSE per joint (N*m):", rmse.round(2))
