import numpy as np
from .utils import log1p_safe

def simulate_eq8(
    n_steps,
    r=1.0, K=10.0, h=1.0,
    c_start=1.0, c_end=2.6771,
    s=0.03,
    x0=9.0,
    dt=1.0,
    obs_sd=0.1,
    flickering=False,
    T=20.0, beta=0.07
):
    c = np.linspace(c_start, c_end, n_steps)
    x = np.zeros(n_steps, dtype=float)
    x[0] = x0
    i = 0.0

    for t in range(n_steps-1):
        drift = r*x[t]*(1.0 - x[t]/K) - c[t]*(x[t]**2)/(x[t]**2 + h**2)
        dW = np.random.normal(0.0, np.sqrt(dt))
        noise = s * x[t] * dW

        inflow = 0.0
        if flickering:
            g = np.random.normal(0.0, 1.0)
            i = (1.0 - 1.0/T) * i + beta * g
            inflow = i

        x[t+1] = x[t] + drift*dt + noise + inflow*dt
        x[t+1] = max(x[t+1], 0.0)

    x_obs = x + np.random.normal(0.0, obs_sd, size=n_steps)
    x_obs = np.maximum(x_obs, 0.0)
    return x, x_obs, c

def count_wells(window_values, kde_bw=0.20, grid_n=256):
    x = np.asarray(window_values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return np.nan

    xmin, xmax = np.percentile(x, 1), np.percentile(x, 99)
    if xmax - xmin < 1e-9:
        return 1.0

    xs = np.linspace(xmin, xmax, grid_n)
    kde = KernelDensity(kernel="gaussian", bandwidth=kde_bw).fit(x.reshape(-1, 1))
    logp = kde.score_samples(xs.reshape(-1, 1))
    p = np.exp(logp - np.max(logp))
    p = p / (np.trapezoid(p, xs) + 1e-12)

    U = -np.log(p + 1e-12)


    d = np.diff(U)
    sign = np.sign(d)
    wells = int(np.sum((sign[:-1] < 0) & (sign[1:] > 0)))

    return float(np.clip(wells, 1, 3))

def potential_contour(x, win_sizes, step=10, kde_bw=0.20):
    x = np.asarray(x, dtype=float)
    T = len(x)
    times = np.arange(0, T, step)
    Z = np.full((len(win_sizes), len(times)), np.nan, dtype=float)

    for wi, W in enumerate(win_sizes):
        half = W // 2
        for ti, t in enumerate(times):
            if t - half < 0 or t + half >= T:
                continue
            seg = x[t - half : t + half]
            Z[wi, ti] = count_wells(seg, kde_bw=kde_bw)

    return times, np.asarray(win_sizes), Z
