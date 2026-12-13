import numpy as np

rng = np.random.default_rng(0)
H, Din, Dout = 8, 6, 5
W1 = rng.normal(size=(H, Din)) * 0.3
b1 = rng.normal(size=H) * 0.1
W2 = rng.normal(size=(Dout, H)) * 0.3
b2 = rng.normal(size=Dout) * 0.1
x = rng.normal(size=Din)
wo = rng.normal(size=3)
wo /= np.linalg.norm(wo)
wgt = 0.7


def loss_and_grad(W1, b1, W2, b2):
    z = W1 @ x + b1
    h = np.maximum(z, 0)
    raw = W2 @ h + b2
    mu_raw = raw[:3]
    nm = np.linalg.norm(mu_raw)
    mu = mu_raw / nm
    kr, ar = raw[3], raw[4]
    kappa = max(kr, 0) ** 2 + 0.1
    A = max(ar, 0) ** 2
    dotv = mu @ wo
    dlc = 1 / kappa - 2 / (np.exp(2 * kappa) - 1)
    loss = -wgt * (np.log(kappa) - np.log(2 * np.pi) - np.log(1 - np.exp(-2 * kappa)) + kappa * (dotv - 1)) + (A - wgt) ** 2

    dMu = -wgt * kappa * wo
    dK = -wgt * (dlc + dotv - 1)
    dA = 2 * (A - wgt)
    dRawMu = (dMu - mu * (mu @ dMu)) / max(nm, 1e-8)
    dKr = dK * 2 * max(kr, 0)
    dAr = dA * 2 * max(ar, 0)
    draw = np.concatenate([dRawMu, [dKr, dAr]])
    dW2 = np.outer(draw, h)
    db2 = draw.copy()
    dz = (W2.T @ draw) * (z > 0)
    dW1 = np.outer(dz, x)
    db1 = dz.copy()
    return loss, dW1, db1, dW2, db2


loss, gW1, gb1, gW2, gb2 = loss_and_grad(W1, b1, W2, b2)
eps = 1e-5


def numeric(arr, setter):
    a = arr.copy()
    out = np.zeros_like(arr)
    for i in np.ndindex(arr.shape):
        old = a[i]
        a[i] = old + eps
        lp, *_ = loss_and_grad(*setter(a))
        a[i] = old - eps
        lm, *_ = loss_and_grad(*setter(a))
        a[i] = old
        out[i] = (lp - lm) / (2 * eps)
    return out


def s1(w): return (w, b1, W2, b2)
def s2(w): return (W1, w, W2, b2)
def s3(w): return (W1, b1, w, b2)
def s4(w): return (W1, b1, W2, w)


for name, ana, num in (
    ("W1", gW1, numeric(W1, s1)),
    ("b1", gb1, numeric(b1, s2)),
    ("W2", gW2, numeric(W2, s3)),
    ("b2", gb2, numeric(b2, s4)),
):
    err = np.max(np.abs(ana - num)) / max(1e-8, np.max(np.abs(num)))
    print(f"{name}: max_rel_grad_error={err:.5f}")
