import numpy as np
import pandas as pd
from scipy.stats import skew
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import het_arch
from sklearn.neighbors import KernelDensity
try:
    import nolds
except ModuleNotFoundError:
    nolds = None

def _cumsum0(a):
    return np.r_[0.0, np.cumsum(a, dtype=float)]

def rolling_moments_centered(x, W):
    x = np.asarray(x, dtype=float)
    n = len(x)
    W = int(W)
    if W < 20:
        raise ValueError("W too small")

    half = W // 2
    centers = np.arange(half, n - half)
    start = centers - half
    end = centers + half

    c1 = _cumsum0(x)
    c2 = _cumsum0(x*x)
    c3 = _cumsum0(x*x*x)

    sum1 = c1[end] - c1[start]
    sum2 = c2[end] - c2[start]
    sum3 = c3[end] - c3[start]

    m = sum1 / W
    mu2 = (sum2 / W) - m*m
    mu2 = np.maximum(mu2, 1e-15)
    mu3 = (sum3 / W) - 3*m*(sum2 / W) + 2*(m**3)

    var_ddof1 = (mu2 * W) / max(W - 1, 1)
    sd = np.sqrt(var_ddof1)

    sk = mu3 / (np.power(mu2, 1.5) + 1e-15)

    out_m = np.full(n, np.nan); out_sd = np.full(n, np.nan); out_sk = np.full(n, np.nan)
    out_m[centers] = m
    out_sd[centers] = sd
    out_sk[centers] = sk
    return out_m, out_sd, out_sk

def rolling_ar1_centered(x, W):
    x = np.asarray(x, dtype=float)
    n = len(x)
    W = int(W)
    half = W // 2
    centers = np.arange(half, n - half)
    start = centers - half
    end = centers + half

    c1 = _cumsum0(x)
    c2 = _cumsum0(x*x)

    sum1 = c1[end] - c1[start]
    sum2 = c2[end] - c2[start]
    mean = sum1 / W
    mu2 = (sum2 / W) - mean*mean
    mu2 = np.maximum(mu2, 1e-15)

    x0 = x[1:]
    x1 = x[:-1]
    cxy = _cumsum0(x0 * x1)

    s2 = start
    e2 = end - 1
    sum_xy = cxy[e2] - cxy[s2]

    sum_x_t   = sum1 - x[start]
    sum_x_tm1 = sum1 - x[end-1]
    m_t   = sum_x_t / (W - 1)
    m_tm1 = sum_x_tm1 / (W - 1)

    cov = (sum_xy / (W - 1)) - m_t * m_tm1

    ar1 = cov / (mu2 + 1e-15)

    out = np.full(n, np.nan)
    out[centers] = ar1
    return out

def dfa_exp(seg):
    if nolds is None:
        raise ModuleNotFoundError("Optional dependency 'nolds' is required for DFA. Install with: pip install nolds")
    seg = np.asarray(seg)
    t = np.arange(len(seg))
    p = np.polyfit(t, seg, 1)
    detr = seg - (p[0]*t + p[1])
    try:
        return nolds.dfa(detr)
    except Exception:
        return np.nan

def rolling_sparse_then_interp(x, W, func, step):
    x = np.asarray(x)
    n = len(x)
    half = W // 2
    centers = np.arange(half, n - half, step)
    vals = np.full(n, np.nan, dtype=float)
    for c in centers:
        seg = x[c-half:c+half]
        vals[c] = func(seg)
    idx = np.where(~np.isnan(vals))[0]
    if len(idx) >= 2:
        full = np.interp(np.arange(n), idx, vals[idx])
        full[:half] = np.nan
        full[n-half:] = np.nan
        return full
    return vals

def best_ar_residuals_by_aic(seg, max_p=10):
    seg = np.asarray(seg)
    best = None
    best_aic = np.inf
    for p in range(1, max_p+1):
        try:
            m = AutoReg(seg, lags=p, old_names=False).fit()
            if m.aic < best_aic:
                best_aic = m.aic
                best = m
        except Exception:
            continue
    if best is None:
        return None, None
    return best, best.resid

def ch_arch_stat_p(seg, max_p=10):
    _, res = best_ar_residuals_by_aic(seg, max_p=max_p)
    if res is None or len(res) < 20:
        return np.nan, np.nan
    lm_stat, lm_pvalue, _, _ = het_arch(res, nlags=1)
    return lm_stat/len(res), lm_pvalue

def rolling_ch_sparse_then_interp(x, W, step, max_p=10):
    x = np.asarray(x)
    n = len(x)
    half = W // 2
    centers = np.arange(half, n - half, step)
    stat = np.full(n, np.nan, dtype=float)
    pval = np.full(n, np.nan, dtype=float)

    for c in centers:
        seg = x[c-half:c+half]
        st, pv = ch_arch_stat_p(seg, max_p=max_p)
        stat[c] = st
        pval[c] = pv

    for arr in (stat, pval):
        idx = np.where(~np.isnan(arr))[0]
        if len(idx) >= 2:
            arr[:] = np.interp(np.arange(n), idx, arr[idx])
            arr[:half] = np.nan
            arr[n-half:] = np.nan
    return stat, pval

def ddj_nonparametric(y, bandwidth=0.06, grid_n=70, k_jump=3.0, sample_step=1):
    y = np.asarray(y, dtype=float)
    dy = np.diff(y)
    y0 = y[:-1]
    y1 = y[1:]

    if sample_step > 1:
        y0s = y0[::sample_step]
        dys = dy[::sample_step]
        y1s = y1[::sample_step]
    else:
        y0s, dys, y1s = y0, dy, y1

    grid = np.linspace(np.percentile(y0s, 1), np.percentile(y0s, 99), grid_n)

    drift = np.zeros_like(grid)
    total_var = np.zeros_like(grid)
    jump_int = np.zeros_like(grid)
    diffusion = np.zeros_like(grid)
    cond_var = np.zeros_like(grid)

    for i, a in enumerate(grid):
        z = (y0s - a) / (bandwidth + 1e-12)
        w = np.exp(-0.5 * z*z)
        w = w / (np.sum(w) + 1e-12)

        mu = np.sum(w * dys)
        v = np.sum(w * (dys - mu)**2)
        sd_loc = np.sqrt(max(v, 1e-12))

        is_jump = np.abs(dys - mu) > (k_jump * sd_loc)
        p_jump = float(np.sum(w * is_jump))

        if np.any(is_jump):
            wj = w * is_jump
            wj = wj / (np.sum(wj) + 1e-12)
            jump_mu = np.sum(wj * dys)
            jump_var = float(np.sum(wj * (dys - jump_mu)**2))
        else:
            jump_var = 0.0

        drift[i] = mu
        total_var[i] = v
        jump_int[i] = p_jump
        diffusion[i] = max(v - p_jump * jump_var, 0.0)

        mu1 = np.sum(w * y1s)
        cond_var[i] = np.sum(w * (y1s - mu1)**2)

    return grid, drift, cond_var, total_var, diffusion, jump_int

def ddj_map_to_time(y, grid, cond_var, total_var, diffusion, jump_int):
    y0 = y[:-1]
    def interp(v):
        return np.interp(y0, grid, v)
    return interp(cond_var), interp(total_var), interp(diffusion), interp(jump_int)

def tv_ar_rls(y, p=1, lam=0.995, delta=1000.0):
    y = np.asarray(y, dtype=float)
    T = len(y)

    b = np.zeros(p + 1, dtype=float)
    P = delta * np.eye(p + 1, dtype=float)
    B = np.full((T, p + 1), np.nan, dtype=float)

    lag_idx = np.arange(1, p + 1)

    for t in range(p, T):
        lags = y[t - lag_idx]
        phi = np.r_[1.0, lags]

        denom = lam + phi @ P @ phi
        K = (P @ phi) / denom
        err = y[t] - phi @ b
        b = b + K * err
        P = (P - np.outer(K, phi) @ P) / lam

        B[t] = b

    return B

def inv_char_root(ar_coefs):
    b = np.asarray(ar_coefs, dtype=float)
    p = len(b)
    if p == 1:
        return abs(b[0])
    poly = np.r_[1.0, -b]
    roots = np.roots(poly)
    return float(1.0 / (np.min(np.abs(roots)) + 1e-12))

def fit_threshold_ar(y, p=3, grid=50, min_frac=0.15):
    y = np.asarray(y, dtype=float)
    T = len(y)
    lag_idx = np.arange(1, p + 1)

    lag1 = y[:-1]
    cands = np.linspace(np.percentile(lag1, 5), np.percentile(lag1, 95), grid)

    def build_xy(idxs):
        X = np.empty((len(idxs), p + 1), dtype=float)
        Y = np.empty(len(idxs), dtype=float)
        for j, t in enumerate(idxs):
            X[j, 0] = 1.0
            X[j, 1:] = y[t - lag_idx]
            Y[j] = y[t]
        return X, Y

    def fit_regime(idxs):
        X, Y = build_xy(idxs)
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        resid = Y - X @ beta
        sigma2 = np.mean(resid**2)
        ll = -0.5 * len(resid) * (np.log(2*np.pi*sigma2 + 1e-12) + 1.0)
        return beta, sigma2, ll

    best = None
    for c in cands:
        idx_low = []
        idx_high = []
        for t in range(p, T):
            (idx_low if y[t-1] <= c else idx_high).append(t)

        if len(idx_low) < min_frac*(T - p) or len(idx_high) < min_frac*(T - p):
            continue

        bL, s2L, llL = fit_regime(idx_low)
        bH, s2H, llH = fit_regime(idx_high)
        ll = llL + llH

        if best is None or ll > best["ll"]:
            best = {"c": c, "bL": bL, "bH": bH, "ll": ll, "s2L": s2L, "s2H": s2H}

    return best

def sensitivity_rolling_metric_fast(x, W_fracs, bws, metric="ar1"):
    x = np.asarray(x, dtype=float)
    taus = np.zeros((len(bws), len(W_fracs)), dtype=float)

    for bi, bw in enumerate(bws):
        _, resid = gaussian_detrend(x, bandwidth=int(bw))
        for wi, frac in enumerate(W_fracs):
            W = int(frac * len(x))
            W = max(W//2*2, 30)
            if metric == "ar1":
                m = rolling_ar1_centered(resid, W)
            elif metric == "sd":
                _, m, _ = rolling_moments_centered(resid, W)
            elif metric == "sk":
                _, _, m = rolling_moments_centered(resid, W)
            else:
                raise ValueError("metric must be ar1/sd/sk")
            taus[bi, wi] = kendall_trend(m)
    return taus

def fit_best_arma_by_aic(x, p_max=5, q_max=5):
    best = None
    best_aic = np.inf
    for p in range(p_max+1):
        for q in range(q_max+1):
            if p == 0 and q == 0:
                continue
            try:
                m = ARIMA(x, order=(p,0,q)).fit()
                if m.aic < best_aic:
                    best = m
                    best_aic = m.aic
            except Exception:
                continue
    return best
