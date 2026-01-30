"""Trend tests, surrogate methods, and p-value utilities."""

import numpy as np
from scipy.stats import kendalltau

def kendall_trend(series):
    y = np.asarray(series)
    idx = np.where(~np.isnan(y))[0]
    if len(idx) < 5:
        return np.nan
    tau, _ = kendalltau(idx, y[idx])
    return tau

def surrogate_pvalues_multi(x, W, bw, n_surr=150):
    """
    Returns:
      observed taus dict, pvalues dict, distributions dict
    """
    _, r = gaussian_detrend(x, bandwidth=bw)
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]

    model = fit_best_arma_by_aic(r, p_max=5, q_max=5)
    if model is None:
        return None, None, None

    # observed taus
    ar1_obs = kendall_trend(rolling_ar1_centered(r, W))
    _, sd_obs, sk_obs = rolling_moments_centered(r, W)
    sd_obs = kendall_trend(sd_obs)
    sk_obs = kendall_trend(sk_obs)

    obs = {"ar1": ar1_obs, "sd": sd_obs, "sk": sk_obs}
    dist = {"ar1": [], "sd": [], "sk": []}

    for _ in range(n_surr):
        sim = np.asarray(model.simulate(nsimulations=len(r)), dtype=float)
        dist["ar1"].append(kendall_trend(rolling_ar1_centered(sim, W)))
        _, sd_s, sk_s = rolling_moments_centered(sim, W)
        dist["sd"].append(kendall_trend(sd_s))
        dist["sk"].append(kendall_trend(sk_s))

    for k in dist:
        dist[k] = np.asarray(dist[k], dtype=float)

    pvals = {k: float((np.sum(dist[k] >= obs[k]) + 1) / (len(dist[k]) + 1)) for k in dist}
    return obs, pvals, dist

def tau_distribution_from_precomputed(dfa_series, n_bins=12, n_chunks=25):
    """Cheap τ distribution from an already computed rolling-DFA series."""
    y = np.asarray(dfa_series, dtype=float)
    idx = np.where(np.isfinite(y))[0]
    if len(idx) < 50:
        return np.array([np.nan])

    y = y[idx]

    n = len(y)
    chunk_len = max(n // n_chunks, 30)
    taus = []
    for s in range(0, n - chunk_len + 1, chunk_len):
        seg = y[s:s+chunk_len]
        taus.append(kendall_trend(seg))
    taus = np.array(taus, dtype=float)
    return taus[np.isfinite(taus)]

def approx_p_grid(tau_grid, dist):
    dist = np.asarray(dist, dtype=float)
    dist = dist[np.isfinite(dist)]
    if len(dist) < 5:
        return np.full_like(tau_grid, np.nan, dtype=float)
    return (dist[:, None, None] >= tau_grid[None, :, :]).mean(axis=0)
