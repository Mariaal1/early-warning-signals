from pathlib import Path

OUT_FIG = Path(__file__).resolve().parents[1] / "outputs" / "figures"
OUT_DATA = Path(__file__).resolve().parents[1] / "outputs" / "data"


OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_DATA.mkdir(parents=True, exist_ok=True)

# TODO:
# 1) Generate / load trajectories (CSD vs flickering) into OUT_DATA
# 2) Compute rolling indicators
# 3) Call plotting.make_figure2..11 and save into OUT_FIG
raise SystemExit("Fill in the pipeline using your notebook's parameter values.")