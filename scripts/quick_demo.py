from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from early_warning_signals.simulation import simulate_eq8
from early_warning_signals.indicators import rolling_ar1_centered, rolling_moments_centered

OUT = Path(__file__).resolve().parents[1] / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

def main(seed: int = 0, n_steps: int = 1500) -> None:
    np.random.seed(seed)

    x_true_csd, x_obs_csd, c_csd = simulate_eq8(n_steps=n_steps, flickering=False)
    np.random.seed(seed)
    x_true_fli, x_obs_fli, c_fli = simulate_eq8(n_steps=n_steps, flickering=True)

    t = np.arange(n_steps)

    W = int(0.5 * len(x_obs_csd))
    ar1 = rolling_ar1_centered(x_obs_csd, W=W)
    mom = rolling_moments_centered(x_obs_csd, W=W)
    sd = np.sqrt(mom["var"].to_numpy())

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, x_obs_csd, label="x(t) CSD (observed)")
    ax.plot(t, x_obs_fli, label="x(t) flickering (observed)", alpha=0.8)
    ax.set_title("Simulated trajectories (observed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "demo_trajectories.png", dpi=200)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, ar1, label="AR(1) (CSD)")
    ax.plot(t, sd, label="SD (CSD)")
    ax.set_title("Rolling indicators (CSD, observed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "demo_indicators.png", dpi=200)

if __name__ == "__main__":
    main()
