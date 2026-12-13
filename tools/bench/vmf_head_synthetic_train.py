import numpy as np

rng = np.random.default_rng(1)
H, Din, Dout = 8, 6, 5
W1 = rng.normal(size=(H, Din)) * 0.3; b1 = rng.normal(size=H) * 0.1
W2 = rng.normal(size=(Dout, H)) * 0.3; b2 = rng.normal(size=Dout) * 0.1
KAPPA_T = 20.0

def target_mu(x):
    v = x[:3] + 0.5
    return v / np.linalg.norm(v)

def sample_vmf(mu, kappa):
    u1 = max(rng.random(), 1e-7)
    tmp = 1 - ((u1 - 1) / u1) * np.exp(-2 * kappa)
    w = np.clip(1 + (np.log(u1) + np.log(tmp)) / kappa, -1, 1)
    phi = 2 * np.pi * rng.random()
    circ = np.array([np.cos(phi), np.sin(phi)]) * np.sqrt(max(0, 1 - w * w))
    up = np.array([0.0, 0.0, 1.0]) if abs(mu[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
    t = np.cross(up, mu); t /= np.linalg.norm(t); b = np.cross(mu, t)
    return circ[0] * t + circ[1] * b + w * mu

N = 2048
X = rng.normal(size=(N, Din))
MU = np.array([target_mu(x) for x in X])
WO = np.array([sample_vmf(m, KAPPA_T) for m in MU])

def forward(x):
    z = W1 @ x + b1; h = np.maximum(z, 0); raw = W2 @ h + b2
    mu = raw[:3] / max(np.linalg.norm(raw[:3]), 1e-8)
    return z, h, raw, mu, max(raw[3], 0) ** 2 + 0.1

lr, batch = 3e-3, 64
for step in range(3000):
    gW1 = np.zeros_like(W1); gb1 = np.zeros_like(b1); gW2 = np.zeros_like(W2); gb2 = np.zeros_like(b2)
    for i in rng.integers(0, N, batch):
        x, wo = X[i], WO[i]
        z, h, raw, mu, kappa = forward(x)
        dotv = mu @ wo
        dlc = 1 / kappa - 2 / (np.exp(2 * kappa) - 1)
        dRawMu = (-kappa * wo - mu * (mu @ (-kappa * wo))) / max(np.linalg.norm(raw[:3]), 1e-8)
        dA = 2 * (max(raw[4], 0) ** 2 - 1.0)
        draw = np.concatenate([dRawMu, [-(dlc + dotv - 1) * 2 * max(raw[3], 0), dA * 2 * max(raw[4], 0)]])
        gW2 += np.outer(draw, h); gb2 += draw
        dz = (W2.T @ draw) * (z > 0)
        gW1 += np.outer(dz, x); gb1 += dz
    W1 -= lr * gW1 / batch; b1 -= lr * gb1 / batch; W2 -= lr * gW2 / batch; b2 -= lr * gb2 / batch

angles, kappas = [], []
for x, m in zip(X[:512], MU[:512]):
    _, _, _, mu, kappa = forward(x)
    angles.append(np.degrees(np.arccos(np.clip(mu @ m, -1, 1)))); kappas.append(kappa)
print(f"mean angular error: {np.mean(angles):.2f} deg   mean kappa: {np.mean(kappas):.2f} (target {KAPPA_T})")
