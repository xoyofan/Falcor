import numpy as np

rng = np.random.default_rng(0)
mu = np.array([0.3, -0.4, 0.5], dtype=np.float64)
mu /= np.linalg.norm(mu)


def sample_w(kappa, n):
    u = rng.random(n)
    tmp = 1 - ((u - 1) / u) * np.exp(-2 * kappa)
    return 1 + (np.log(u) + np.log(tmp)) / kappa


def cdf_w(w, kappa):
    return (np.exp(kappa * w) - np.exp(-kappa)) / (np.exp(kappa) - np.exp(-kappa))


def pdf_theta(theta, kappa):
    # vMF pdf on the sphere as a function of the polar angle from mu.
    return kappa / (2 * np.pi * (1 - np.exp(-2 * kappa))) * np.exp(kappa * (np.cos(theta) - 1))


for kappa in (0.5, 5.0, 50.0):
    w = np.sort(sample_w(kappa, 400000))
    ks = np.max(np.abs(cdf_w(w, kappa) - np.arange(1, w.size + 1) / w.size))
    theta = np.linspace(0, np.pi, 200001)
    integral = 2 * np.pi * np.trapz(pdf_theta(theta, kappa) * np.sin(theta), theta)
    print(f"kappa={kappa:5.1f}  KS={ks:.5f}  pdf_integral={integral:.6f}")
