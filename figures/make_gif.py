"""Demo animation: a sliding 'oscilloscope' over the +3 dBm trace.

Top: neighbour powers. Middle: the 300-3000 Hz sensing band — measured (red), after
cancellation (green), truth (cyan, dashed). Bottom: running alarm state of the CFAR detector on
the raw and on the cancelled trace. Frames go to results/frames/, then tools/mkgif.py-style
assembly into assets/demo.gif.
"""
import sys, pathlib
import numpy as np
import scipy.signal as ss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from common import FS_SENSE, EVENTS  # noqa: E402
from isacfiber.sensing import vibration, stft_energy  # noqa: E402

BG, PANEL, TXT, MUT = "#070b1a", "#0f1530", "#e8ecff", "#8f9bd0"
CYAN, MAG, AMBER, LIME, VIOLET, RED = "#19e3ff", "#ff3ea5", "#ffc23d", "#8cff5a", "#9d7bff", "#ff5a5a"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": "#2a3466",
                     "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": MUT, "text.color": TXT,
                     "font.size": 10})

d = dict(np.load(ROOT / "results" / "trace_P+3.npz"))
theta = d["raw"] - d["vib"] - d["laser"]
vib = vibration(d["t"], EVENTS)
raw = theta + vib + d["laser"]
clean = raw - d["pred_self"]
truth = vib + d["laser"]
t = d["t"] * 1e3
rel = d["rel"]
BAND = ss.butter(4, [300, 3000], "bandpass", fs=FS_SENSE, output="sos")
band = lambda x: ss.sosfilt(BAND, x - x[0])
br, bc, bt = 1e3 * band(raw), 1e3 * band(clean), 1e3 * band(truth)
alarm = {}
for name, x in (("raw", raw), ("clean", clean)):
    te, e, *_ = stft_energy(band(x), FS_SENSE, band=(300, 3000), win=128, hop=16)
    alarm[name] = (te * 1e3, e > 6 * np.median(e))

out = ROOT / "results" / "frames"
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*.png"):
    f.unlink()
W = 12.0                                           # window width, ms
ends = np.linspace(W, t[-1], 44)
for i, te_ in enumerate(ends):
    m = (t >= te_ - W) & (t <= te_)
    fig, ax = plt.subplots(3, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [0.7, 1.6, 0.55]})
    for ch, c, lab in ((1, MAG, "−50 GHz pilot 1.3 kHz"), (3, AMBER, "+50 GHz pilot 2.15 kHz"), (4, LIME, "+100 GHz add/drop")):
        ax[0].plot(t[m], rel[m, ch], color=c, lw=1.3, label=lab)
    ax[0].set_ylim(-0.1, 1.3); ax[0].set_ylabel("neighbour\npower")
    ax[0].legend(fontsize=7.5, loc="center left", ncol=3, frameon=False)
    ax[1].plot(t[m], br[m], color=RED, lw=1.0, label="measured")
    ax[1].plot(t[m], bc[m], color=LIME, lw=1.3, label="after self-calibrating cancellation")
    ax[1].plot(t[m], bt[m], color=CYAN, lw=1.0, ls="--", label="truth")
    ax[1].set_ylim(-280, 280); ax[1].set_ylabel("phase, 0.3–3 kHz\n(mrad)")
    ax[1].legend(fontsize=8, loc="upper left", ncol=3, frameon=False)
    for k, (name, col, y) in enumerate((("raw", RED, 1), ("clean", LIME, 0))):
        ta, al = alarm[name]
        mm = (ta >= te_ - W) & (ta <= te_)
        ax[2].fill_between(ta[mm], y - 0.35, y + 0.35, where=al[mm], color=col, step="mid", alpha=0.9)
        ax[2].plot(ta[mm], np.full(mm.sum(), y), color=col, lw=0.6, alpha=0.4)
    ax[2].set_yticks([0, 1], ["cancelled", "raw"]); ax[2].set_ylim(-0.6, 1.6); ax[2].set_ylabel("alarm")
    ax[2].set_xlabel("time (ms)")
    for a in ax:
        a.axvline(20, color=AMBER, lw=0.8, ls=":"); a.axvline(35, color=VIOLET, lw=0.8, ls=":")
    for x0, lab, c in ((20, "neighbour added", AMBER), (35, "real knock", VIOLET)):
        if te_ - W < x0 < te_ - 1.5:
            ax[1].text(x0 + 0.2, -255, lab, color=c, fontsize=8.5)
    ax[2].set_xlim(te_ - W, te_)
    fig.suptitle("In-service vibration sensing on a live 16-QAM channel — +3 dBm, 5 × 32 GBd, 800 km",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / f"f{i:03d}.png", dpi=90)
    plt.close(fig)

fr = []
for f in sorted(out.glob("*.png")):
    im = Image.open(f).convert("RGB")
    fr.append(im.convert("P", palette=Image.ADAPTIVE, colors=96))
fr = fr + [fr[-1]] * 8
gif = ROOT / "assets" / "demo.gif"
fr[0].save(gif, save_all=True, append_images=fr[1:], duration=110, loop=0, optimize=True)
print(gif, len(fr), gif.stat().st_size // 1024, "KB")
