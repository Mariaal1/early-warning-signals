"""Small helpers (no heavy dependencies)."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau, skew

def zscore(x):
    x = np.asarray(x)
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)

def log1p_safe(x):
    return np.log(np.maximum(x, 0) + 1.0)

def gaussian_detrend(x, bandwidth):
    smooth = gaussian_filter1d(x, sigma=bandwidth, mode="nearest")
    resid = x - smooth
    return smooth, resid
