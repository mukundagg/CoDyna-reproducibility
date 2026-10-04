"""
Load inviscid Burgers identification and prognosis pkl figures,
apply scientific notation to colorbar axes whose tick values are small (<0.01),
and re-save as PDF.
"""

import pickle
import warnings
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import scienceplots  # noqa: F401
from pathlib import Path

warnings.filterwarnings("ignore")
plt.style.use(["science", "ieee"])

PLOTS_DIR = Path(__file__).parent


def fix_colorbar_axes(fig):
    for ax in fig.axes:
        ticks = ax.get_yticks()
        if len(ticks) == 0:
            continue
        max_abs = (
            max(abs(t) for t in ticks if t != 0.0)
            if any(t != 0 for t in ticks)
            else 0.0
        )
        if max_abs > 0 and max_abs < 0.01:
            ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            ax.yaxis.get_offset_text().set_fontsize(6)
        # round normal-scale colorbars to 2 decimal places where all ticks are <10
        elif max_abs > 0 and max_abs <= 10:
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2g"))


for pkl_name, pdf_name in [
    (
        "inviscid_burgers_identification_publication.pkl",
        "inviscid_burgers_identification_fixed.pdf",
    ),
    (
        "inviscid_burgers_prognosis_publication.pkl",
        "inviscid_burgers_prognosis_fixed.pdf",
    ),
]:
    pkl_path = PLOTS_DIR / pkl_name
    pdf_path = PLOTS_DIR / pdf_name
    with open(pkl_path, "rb") as f:
        fig = pickle.load(f)
    # remove suptitle / figure title
    if fig._suptitle:
        fig._suptitle.set_visible(False)
    # remove all subplot titles
    for ax in fig.axes:
        ax.set_title("")
        ax.tick_params(axis="x", pad=6)
        ax.xaxis.labelpad = 8
    fix_colorbar_axes(fig)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.1, dpi=200)
    plt.close(fig)
    print(f"Saved {pdf_path}")
