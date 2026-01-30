"""Plotting helpers + reproduction-style figure builders."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from .config import (COL_BLACK, COL_RED, COL_BLUE, COL_GREEN, COL_CYAN, COL_ORANGE)

def panel_letter(ax, s):
    ax.text(0.97, 0.90, s, transform=ax.transAxes,
            ha="right", va="top", fontsize=12)

def clean_axes(ax):
    ax.grid(False)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)

def make_figure2(
    x_csd_pre, smooth_csd, resid_csd,
    x_fli, x_fli_logz,
    W_CSD, W_FLI,
    ar1_csd_orig, sd_csd_orig, sk_csd_orig,
    ar1_csd_res,  sd_csd_res,  sk_csd_res,
    ar1_fli_raw,  sd_fli_raw,  sk_fli_raw,
    ar1_fli_logz, sd_fli_logz, sk_fli_logz,
    tau_ar1_csd_orig, tau_ar1_csd_res,
    tau_sd_csd_orig,  tau_sd_csd_res,
    tau_sk_csd_orig,  tau_sk_csd_res,
    tau_ar1_fli_raw,  tau_ar1_fli_logz,
    tau_sd_fli_raw,   tau_sd_fli_logz,
    tau_sk_fli_raw,   tau_sk_fli_logz,
):
    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.1, 0.9, 0.9, 0.9], hspace=0.25, wspace=0.25)

    axA = fig.add_subplot(gs[0,0])
    axA.plot(x_csd_pre, color=COL_BLACK, lw=1)
    axA.plot(smooth_csd, color=COL_RED, lw=2)
    axA.set_title("critical slowing down dataset")
    axA.set_ylabel("resource\nbiomass")
    panel_letter(axA, "A")
    y0 = np.nanmin(x_csd_pre) + 0.10*(np.nanmax(x_csd_pre)-np.nanmin(x_csd_pre))
    axA.plot([50, 50+W_CSD], [y0, y0], color=COL_BLACK, lw=2)
    axA.text(50 + W_CSD*0.25, y0 + 0.03*(np.nanmax(x_csd_pre)-np.nanmin(x_csd_pre)),
             "rolling window", fontsize=10)
    clean_axes(axA)

    axB = fig.add_subplot(gs[0,1])
    axB.plot(x_fli, color=COL_BLACK, lw=1)
    axB.set_title("flickering dataset")
    panel_letter(axB, "B")
    clean_axes(axB)

    axC = fig.add_subplot(gs[1,0], sharex=axA)
    axC.plot(resid_csd, color=COL_BLUE, lw=1)
    axC.set_ylabel("")
    axC.text(0.98, 0.10, "residuals", color=COL_BLUE, transform=axC.transAxes,
             ha="right", va="bottom", fontsize=11)
    panel_letter(axC, "C")
    clean_axes(axC)

    axD = fig.add_subplot(gs[1,1], sharex=axB)
    axD.plot(x_fli_logz, color=COL_BLUE, lw=1)
    axD.text(0.98, 0.10, "standardized-log-transformed data", color=COL_BLUE,
             transform=axD.transAxes, ha="right", va="bottom", fontsize=10)
    panel_letter(axD, "D")
    clean_axes(axD)

    axE = fig.add_subplot(gs[2,0], sharex=axA)
    axE.plot(ar1_csd_orig, color=COL_BLACK, lw=1.5)
    axE.plot(ar1_csd_res,  color=COL_BLUE,  lw=1.5)
    axE.set_title("autocorrelation at-lag-1 (AR(1))", loc="left")
    axE.text(0.02, 0.80, f"Kendall τ= {tau_ar1_csd_orig:.3f}", transform=axE.transAxes, color=COL_BLACK)
    axE.text(0.02, 0.62, f"Kendall τ= {tau_ar1_csd_res:.3f}",  transform=axE.transAxes, color=COL_BLUE)
    panel_letter(axE, "E")
    clean_axes(axE)

    axF = fig.add_subplot(gs[2,1], sharex=axB)
    axF.plot(ar1_fli_raw,  color=COL_BLACK, lw=1.5)
    axF.plot(ar1_fli_logz, color=COL_BLUE,  lw=1.5)
    axF.set_title("autocorrelation at-lag-1 (AR(1))", loc="left")
    axF.text(0.02, 0.80, f"Kendall τ= {tau_ar1_fli_raw:.3f}",  transform=axF.transAxes, color=COL_BLACK)
    axF.text(0.02, 0.62, f"Kendall τ= {tau_ar1_fli_logz:.3f}", transform=axF.transAxes, color=COL_BLUE)
    panel_letter(axF, "F")
    clean_axes(axF)

    axG = fig.add_subplot(gs[3,0], sharex=axA)
    axG.plot(sd_csd_orig, color=COL_BLACK, lw=1.5)
    axG.plot(sd_csd_res,  color=COL_BLUE,  lw=1.5)
    axG.set_title("standard deviation", loc="left")
    axG.text(0.02, 0.80, f"Kendall τ= {tau_sd_csd_orig:.3f}", transform=axG.transAxes, color=COL_BLACK)
    axG.text(0.02, 0.62, f"Kendall τ= {tau_sd_csd_res:.3f}",  transform=axG.transAxes, color=COL_BLUE)
    panel_letter(axG, "G")
    axG.set_xlabel("time")
    clean_axes(axG)

    axH = fig.add_subplot(gs[3,1], sharex=axB)
    axH.plot(sd_fli_raw,  color=COL_BLACK, lw=1.5)
    axH.plot(sd_fli_logz, color=COL_BLUE,  lw=1.5)
    axH.set_title("standard deviation", loc="left")
    axH.text(0.02, 0.80, f"Kendall τ= {tau_sd_fli_raw:.3f}",  transform=axH.transAxes, color=COL_BLACK)
    axH.text(0.02, 0.62, f"Kendall τ= {tau_sd_fli_logz:.3f}", transform=axH.transAxes, color=COL_BLUE)
    panel_letter(axH, "H")
    axH.set_xlabel("time")
    clean_axes(axH)

    plt.tight_layout()
    plt.show()

    fig2b = plt.figure(figsize=(12, 3.2))
    gs2 = fig2b.add_gridspec(1, 2, wspace=0.25)

    axI = fig2b.add_subplot(gs2[0,0])
    axI.plot(sk_csd_orig, color=COL_BLACK, lw=1.5)
    axI.plot(sk_csd_res,  color=COL_BLUE,  lw=1.5)
    axI.set_title("skewness", loc="left")
    axI.text(0.02, 0.82, f"Kendall τ= {tau_sk_csd_orig:.3f}", transform=axI.transAxes, color=COL_BLACK)
    axI.text(0.02, 0.64, f"Kendall τ= {tau_sk_csd_res:.3f}",  transform=axI.transAxes, color=COL_BLUE)
    panel_letter(axI, "I")
    axI.set_xlabel("time")
    clean_axes(axI)

    axJ = fig2b.add_subplot(gs2[0,1])
    axJ.plot(sk_fli_raw,  color=COL_BLACK, lw=1.5)
    axJ.plot(sk_fli_logz, color=COL_BLUE,  lw=1.5)
    axJ.set_title("skewness", loc="left")
    axJ.text(0.02, 0.82, f"Kendall τ= {tau_sk_fli_raw:.3f}",  transform=axJ.transAxes, color=COL_BLACK)
    axJ.text(0.02, 0.64, f"Kendall τ= {tau_sk_fli_logz:.3f}", transform=axJ.transAxes, color=COL_BLUE)
    panel_letter(axJ, "J")
    axJ.set_xlabel("time")
    clean_axes(axJ)

    plt.tight_layout()
    plt.show()

def make_figure3(x_csd_pre, dfa_csd, x_fli, dfa_fli, taus_csd, taus_fli):
    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(2, 3, width_ratios=[2.2, 2.2, 1.2], wspace=0.35, hspace=0.35)

    axA = fig.add_subplot(gs[0,0])
    axA.plot(x_csd_pre, color=COL_BLUE, lw=1.2)
    axA.set_title("critical slowing down dataset")
    axA.set_ylabel("resource\nbiomass")
    panel_letter(axA, "A"); clean_axes(axA)

    axB = fig.add_subplot(gs[1,0], sharex=axA)
    axB.plot(dfa_csd, color=COL_GREEN, lw=1.2)
    axB.set_ylabel("DFA")
    axB.set_xlabel("time")
    panel_letter(axB, "B"); clean_axes(axB)

    axC = fig.add_subplot(gs[0,1])
    axC.plot(x_fli, color=COL_BLUE, lw=1.0)
    axC.set_title("flickering dataset")
    panel_letter(axC, "C"); clean_axes(axC)

    axD = fig.add_subplot(gs[1,1], sharex=axC)
    axD.plot(dfa_fli, color=COL_GREEN, lw=1.0)
    axD.set_ylabel("DFA")
    axD.set_xlabel("time")
    panel_letter(axD, "D"); clean_axes(axD)

    axE = fig.add_subplot(gs[0,2])
    axE.hist(taus_csd, bins=12, color=COL_BLACK)
    axE.set_xlabel("Kendall τ")
    axE.set_ylabel("occurence")
    panel_letter(axE, "E"); clean_axes(axE)

    axF = fig.add_subplot(gs[1,2])
    axF.hist(taus_fli, bins=12, color=COL_BLACK)
    axF.set_xlabel("Kendall τ")
    axF.set_ylabel("occurence")
    panel_letter(axF, "F"); clean_axes(axF)

    plt.tight_layout()
    plt.show()

def make_figure4(x_csd_pre, ch_csd_stat, x_fli, ch_fli_stat, Wbar_csd=100, Wbar_fli=1000, sig_line=0.0):
    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.25, wspace=0.25)

    axA = fig.add_subplot(gs[0,0])
    axA.plot(x_csd_pre, color=COL_BLACK, lw=1)
    axA.set_title("critical slowing down dataset")
    axA.set_ylabel("resource biomass")
    panel_letter(axA, "A"); clean_axes(axA)

    axB = fig.add_subplot(gs[0,1])
    axB.plot(x_fli, color=COL_BLACK, lw=1)
    axB.set_title("flickering dataset")
    panel_letter(axB, "B"); clean_axes(axB)

    axC = fig.add_subplot(gs[1,0], sharex=axA)
    axC.plot(ch_csd_stat, "o", ms=2.5, color=COL_BLACK)
    axC.axhline(sig_line, color=COL_RED, ls="--", lw=1.5)
    y0 = np.nanmin(ch_csd_stat[np.isfinite(ch_csd_stat)]) + 0.1*(np.nanmax(ch_csd_stat[np.isfinite(ch_csd_stat)])-np.nanmin(ch_csd_stat[np.isfinite(ch_csd_stat)]))
    axC.plot([50, 50+Wbar_csd], [y0, y0], color=COL_BLACK, lw=2)
    axC.text(50 + Wbar_csd*0.2, y0, "rolling window", va="bottom")
    axC.set_xlabel("time")
    axC.set_ylabel("conditional heteroskedasticity")
    panel_letter(axC, "C"); clean_axes(axC)

    axD = fig.add_subplot(gs[1,1], sharex=axB)
    axD.plot(ch_fli_stat, "o", ms=2.0, color=COL_BLACK)
    axD.axhline(sig_line, color=COL_RED, ls="--", lw=1.5)
    y0 = np.nanmin(ch_fli_stat[np.isfinite(ch_fli_stat)]) + 0.1*(np.nanmax(ch_fli_stat[np.isfinite(ch_fli_stat)])-np.nanmin(ch_fli_stat[np.isfinite(ch_fli_stat)]))
    axD.plot([200, 200+Wbar_fli], [y0, y0], color=COL_BLACK, lw=2)
    axD.text(200 + Wbar_fli*0.2, y0, "rolling window", va="bottom")
    axD.set_xlabel("time")
    panel_letter(axD, "D"); clean_axes(axD)

    plt.tight_layout()
    plt.show()

def make_figure5(y_csd, cond_csd_t, tot_csd_t, diff_csd_t, jump_csd_t,
                 grid_csd, cond_csd_g, tot_csd_g, diff_csd_g, jump_csd_g):
    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(5, 2, width_ratios=[2.2, 1.2], hspace=0.25, wspace=0.3)

    axA = fig.add_subplot(gs[0,0])
    axA.plot(y_csd, color=COL_BLACK, lw=1)
    axA.set_title("critical slowing down dataset")
    axA.set_ylabel("resource biomass")
    panel_letter(axA, "A"); clean_axes(axA)

    axB = fig.add_subplot(gs[1,0], sharex=axA)
    axB.plot(cond_csd_t, color=COL_GREEN, lw=1.2)
    axB.set_ylabel("conditional variance")
    panel_letter(axB, "B"); clean_axes(axB)

    axC = fig.add_subplot(gs[2,0], sharex=axA)
    axC.plot(tot_csd_t, color=COL_BLUE, lw=1.2)
    axC.set_ylabel("total variance")
    panel_letter(axC, "C"); clean_axes(axC)

    axD = fig.add_subplot(gs[3,0], sharex=axA)
    axD.plot(diff_csd_t, color=COL_CYAN, lw=1.2)
    axD.set_ylabel("diffusion")
    panel_letter(axD, "D"); clean_axes(axD)

    axE = fig.add_subplot(gs[4,0], sharex=axA)
    axE.plot(jump_csd_t, color=COL_RED, lw=1.2)
    axE.set_ylabel("jump intensity")
    axE.set_xlabel("time")
    panel_letter(axE, "E"); clean_axes(axE)

    axF = fig.add_subplot(gs[1,1])
    axF.plot(grid_csd, cond_csd_g, color=COL_GREEN, lw=2)
    panel_letter(axF, "F"); clean_axes(axF)

    axG = fig.add_subplot(gs[2,1], sharex=axF)
    axG.plot(grid_csd, tot_csd_g, color=COL_BLUE, lw=2)
    panel_letter(axG, "G"); clean_axes(axG)

    axH = fig.add_subplot(gs[3,1], sharex=axF)
    axH.plot(grid_csd, diff_csd_g, color=COL_CYAN, lw=2)
    panel_letter(axH, "H"); clean_axes(axH)

    axI = fig.add_subplot(gs[4,1], sharex=axF)
    axI.plot(grid_csd, jump_csd_g, color=COL_RED, lw=2)
    axI.set_xlabel("resource biomass")
    panel_letter(axI, "I"); clean_axes(axI)

    plt.tight_layout()
    plt.show()

def make_figure6(y_fli, cond_fli_t, tot_fli_t, diff_fli_t, jump_fli_t,
                 grid_fli, cond_fli_g, tot_fli_g, diff_fli_g, jump_fli_g):
    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(5, 2, width_ratios=[2.2, 1.2], hspace=0.25, wspace=0.3)

    axA = fig.add_subplot(gs[0,0])
    axA.plot(y_fli, color=COL_BLACK, lw=1)
    axA.set_title("flickering dataset")
    axA.set_ylabel("resource biomass")
    panel_letter(axA, "A"); clean_axes(axA)

    axB = fig.add_subplot(gs[1,0], sharex=axA)
    axB.plot(cond_fli_t, color=COL_GREEN, lw=1.2)
    axB.set_ylabel("conditional variance")
    panel_letter(axB, "B"); clean_axes(axB)

    axC = fig.add_subplot(gs[2,0], sharex=axA)
    axC.plot(tot_fli_t, color=COL_BLUE, lw=1.2)
    axC.set_ylabel("total variance")
    panel_letter(axC, "C"); clean_axes(axC)

    axD = fig.add_subplot(gs[3,0], sharex=axA)
    axD.plot(diff_fli_t, color=COL_CYAN, lw=1.2)
    axD.set_ylabel("diffusion")
    panel_letter(axD, "D"); clean_axes(axD)

    axE = fig.add_subplot(gs[4,0], sharex=axA)
    axE.plot(jump_fli_t, color=COL_RED, lw=1.2)
    axE.set_ylabel("jump intensity")
    axE.set_xlabel("time")
    panel_letter(axE, "E"); clean_axes(axE)

    axF = fig.add_subplot(gs[1,1])
    axF.plot(grid_fli, cond_fli_g, color=COL_GREEN, lw=2)
    panel_letter(axF, "F"); clean_axes(axF)

    axG = fig.add_subplot(gs[2,1], sharex=axF)
    axG.plot(grid_fli, tot_fli_g, color=COL_BLUE, lw=2)
    panel_letter(axG, "G"); clean_axes(axG)

    axH = fig.add_subplot(gs[3,1], sharex=axF)
    axH.plot(grid_fli, diff_fli_g, color=COL_CYAN, lw=2)
    panel_letter(axH, "H"); clean_axes(axH)

    axI = fig.add_subplot(gs[4,1], sharex=axF)
    axI.plot(grid_fli, jump_fli_g, color=COL_RED, lw=2)
    axI.set_xlabel("resource biomass")
    panel_letter(axI, "I"); clean_axes(axI)

    plt.tight_layout()
    plt.show()

def make_figure7(y_csd_z, yhat_ar1, b0_ar1, lam1,
                 yhat_ar3, b0_ar3, lam3):
    fig = plt.figure(figsize=(12, 5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 0.8], hspace=0.25, wspace=0.25)

    # A: AR(1) fit
    axA = fig.add_subplot(gs[0,0])
    axA.plot(y_csd_z, "k.", ms=3)
    axA.plot(yhat_ar1, color=COL_BLUE, lw=2)
    axA.plot(b0_ar1,  color=COL_GREEN, lw=2)
    axA.set_title("critical slowing down dataset")
    axA.text(0.03, 0.15, "AR(1)", transform=axA.transAxes, fontsize=11)
    panel_letter(axA, "A"); clean_axes(axA)

    axC = fig.add_subplot(gs[1,0], sharex=axA)
    axC.plot(lam1, color=COL_RED, lw=2)
    axC.axhline(1.0, color=COL_BLACK, ls="--", lw=1)
    axC.set_ylabel("λ")
    axC.set_xlabel("time")
    panel_letter(axC, "C"); clean_axes(axC)

    # B: AR(3) fit
    axB = fig.add_subplot(gs[0,1], sharex=axA)
    axB.plot(y_csd_z, "k.", ms=3)
    axB.plot(yhat_ar3, color=COL_BLUE, lw=2)
    axB.plot(b0_ar3,  color=COL_GREEN, lw=2)
    axB.text(0.03, 0.15, "AR(3)", transform=axB.transAxes, fontsize=11)
    panel_letter(axB, "B"); clean_axes(axB)

    axD = fig.add_subplot(gs[1,1], sharex=axB)
    axD.plot(lam3, color=COL_RED, lw=2)
    axD.axhline(1.0, color=COL_BLACK, ls="--", lw=1)
    axD.set_xlabel("time")
    panel_letter(axD, "D"); clean_axes(axD)

    plt.tight_layout()
    plt.show()

def make_figure8(y, yhat, b0_step, c_hat):
    fig, ax = plt.subplots(1, 1, figsize=(12, 3.2))
    ax.plot(y, color=COL_BLACK, lw=2, label="resource biomass")
    ax.plot(b0_step, color=COL_RED, lw=2, label="b0")
    ax.axhline(c_hat, color=COL_ORANGE, ls="--", lw=2, label="c")
    ax.plot(yhat, "o", color=COL_BLUE, ms=4, label="predicted resource biomass")
    ax.set_title("flickering dataset")
    ax.set_xlabel("time")
    ax.legend(frameon=False, loc="lower left", ncol=4)
    clean_axes(ax)
    plt.tight_layout()
    plt.show()

def make_figure9(t_csd, w_csd, Z_csd, t_fli, w_fli, Z_fli):
    colors = ["red", "green", "cyan", "magenta", "blue", "yellow"]
    cmap = ListedColormap(colors)
    bounds = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 99]
    norm = BoundaryNorm(bounds, cmap.N)

    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(2, 1, hspace=0.35)

    axA = fig.add_subplot(gs[0,0])
    imA = axA.imshow(Z_csd, aspect="auto", origin="lower",
                     extent=[t_csd[0], t_csd[-1], w_csd[0], w_csd[-1]],
                     cmap=cmap, norm=norm, interpolation="nearest")
    axA.set_title("critical slowing down dataset")
    axA.set_ylabel("window")
    panel_letter(axA, "A"); clean_axes(axA)

    axB = fig.add_subplot(gs[1,0])
    imB = axB.imshow(Z_fli, aspect="auto", origin="lower",
                     extent=[t_fli[0], t_fli[-1], w_fli[0], w_fli[-1]],
                     cmap=cmap, norm=norm, interpolation="nearest")
    axB.set_title("flickering dataset")
    axB.set_xlabel("time")
    axB.set_ylabel("window")
    panel_letter(axB, "B"); clean_axes(axB)

    cbar = fig.colorbar(imB, ax=[axA, axB], fraction=0.02, pad=0.02, ticks=[1,2,3,4,5,6])
    cbar.ax.set_yticklabels(["1", "2", "3", "4", "5", ">5"])
    cbar.set_label("Number of wells")

    plt.tight_layout()
    plt.show()

def make_figure10(bws, W_fracs, tau_ar1_grid, tau_sd_grid, tau_sk_grid,
                  tau_ar1_dist, tau_sd_dist, tau_sk_dist,
                  W0_frac, bw0):
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.2, 1.0], hspace=0.35, wspace=0.35)

    def contour(ax, Z, letter):
        im = ax.contourf(W_fracs, bws, Z, levels=12)
        panel_letter(ax, letter)
        ax.set_ylabel("filtering bandwidth")
        clean_axes(ax)
        ax.plot([W0_frac], [bw0], marker="v", color=COL_BLACK, ms=8)
        return im

    axA = fig.add_subplot(gs[0,0])
    imA = contour(axA, tau_ar1_grid, "A")

    axB = fig.add_subplot(gs[0,1])
    axB.hist(tau_ar1_dist, bins=18, color=COL_BLUE)
    axB.set_xlabel("Kendall τ")
    axB.set_ylabel("occurence")
    panel_letter(axB, "B"); clean_axes(axB)

    axC = fig.add_subplot(gs[1,0])
    imC = contour(axC, tau_sd_grid, "C")

    axD = fig.add_subplot(gs[1,1])
    axD.hist(tau_sd_dist, bins=18, color=COL_BLUE)
    axD.set_xlabel("Kendall τ")
    axD.set_ylabel("occurence")
    panel_letter(axD, "D"); clean_axes(axD)

    axE = fig.add_subplot(gs[2,0])
    imE = contour(axE, tau_sk_grid, "E")
    axE.set_xlabel("rolling window size")
    axE.set_ylabel("filtering bandwidth")

    axF = fig.add_subplot(gs[2,1])
    axF.hist(tau_sk_dist, bins=18, color=COL_BLUE)
    axF.set_xlabel("Kendall τ")
    axF.set_ylabel("occurence")
    panel_letter(axF, "F"); clean_axes(axF)

    cbar = fig.colorbar(imA, ax=[axA, axC, axE], fraction=0.03, pad=0.02)
    cbar.set_label("Kendall τ")

    plt.tight_layout()
    plt.show()

def make_figure11(bws, W_fracs, p_ar1, p_sd, p_sk,
                  dist_ar1, dist_sd, dist_sk,
                  p_level=0.1, obs_ar1=None, obs_sd=None, obs_sk=None,
                  W0_frac=None, bw0=None):
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.2, 1.0], hspace=0.35, wspace=0.35)

    def contour_p(ax, P, letter):
        im = ax.contourf(W_fracs, bws, P, levels=12, vmin=0, vmax=1)
        panel_letter(ax, letter)
        ax.set_ylabel("filtering bandwidth")
        clean_axes(ax)
        if W0_frac is not None and bw0 is not None:
            ax.plot([W0_frac], [bw0], marker="v", color=COL_BLACK, ms=8)
        return im

    axA = fig.add_subplot(gs[0,0])
    imA = contour_p(axA, p_ar1, "A")

    axB = fig.add_subplot(gs[0,1])
    axB.hist(dist_ar1, bins=18, color=COL_BLUE)
    axB.axvline(p_level, color=COL_BLACK, ls="--", lw=1.5)
    if obs_ar1 is not None:
        axB.plot([obs_ar1], [0], marker="v", mfc="none", mec=COL_BLACK, ms=8)
    axB.set_xlabel("Kendall τ")
    axB.set_ylabel("occurence")
    axB.text(0.98, 0.95, "P-level:0.1", transform=axB.transAxes, ha="right", va="top", rotation=90)
    panel_letter(axB, "B"); clean_axes(axB)

    axC = fig.add_subplot(gs[1,0])
    imC = contour_p(axC, p_sd, "C")

    axD = fig.add_subplot(gs[1,1])
    axD.hist(dist_sd, bins=18, color=COL_GREEN)
    axD.axvline(p_level, color=COL_BLACK, ls="--", lw=1.5)
    if obs_sd is not None:
        axD.plot([obs_sd], [0], marker="v", mfc="none", mec=COL_BLACK, ms=8)
    axD.set_xlabel("Kendall τ")
    axD.set_ylabel("occurence")
    axD.text(0.98, 0.95, "P-level:0.1", transform=axD.transAxes, ha="right", va="top", rotation=90)
    panel_letter(axD, "D"); clean_axes(axD)

    axE = fig.add_subplot(gs[2,0])
    imE = contour_p(axE, p_sk, "E")
    axE.set_xlabel("rolling window size")

    axF = fig.add_subplot(gs[2,1])
    axF.hist(dist_sk, bins=18, color=COL_RED)
    axF.axvline(p_level, color=COL_BLACK, ls="--", lw=1.5)
    if obs_sk is not None:
        axF.plot([obs_sk], [0], marker="v", mfc="none", mec=COL_BLACK, ms=8)
    axF.set_xlabel("Kendall τ")
    axF.set_ylabel("occurence")
    axF.text(0.98, 0.95, "P-level:0.1", transform=axF.transAxes, ha="right", va="top", rotation=90)
    panel_letter(axF, "F"); clean_axes(axF)

    cbar = fig.colorbar(imA, ax=[axA, axC, axE], fraction=0.03, pad=0.02)
    cbar.set_label("P value")

    plt.tight_layout()
    plt.show()
