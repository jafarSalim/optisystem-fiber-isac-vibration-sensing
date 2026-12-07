"""All analysis that is not a simulation, and every figure. Reads results/ and cache/, writes
results/analysis.json and assets/fig_*.png. Run after experiments/run_all.sh (or its steps)."""
import json
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from common import CFG, FS_SENSE, EVENTS, LINEWIDTH                    # noqa: E402
import scipy.signal as ss                                               # noqa: E402
from isacfiber.simulate import run_blocks, symbols                     # noqa: E402
from isacfiber.sensing import (fit_kernel, highpass, psd, tone_amp, stft_energy, detect_events, vibration)  # noqa: E402
from isacfiber.dsp import comm_snr_db                                  # noqa: E402

RES, A = ROOT / "results", ROOT / "assets"
A.mkdir(exist_ok=True)
BG, PANEL, LINE, TXT, MUT = "#070a1f", "#0e1330", "#26305e", "#e9ecff", "#8c93c4"
CYAN, MAG, AMBER, LIME, VIOLET, RED = "#19e3ff", "#ff3ea5", "#ffc23d", "#8cff5a", "#9d7bff", "#ff5a5a"
PAL = [CYAN, MAG, AMBER, VIOLET, RED]
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": LINE, "axes.labelcolor": TXT,
                     "xtick.color": MUT, "ytick.color": MUT, "text.color": TXT, "font.size": 11, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "grid.color": LINE})
K = CFG.n_ch
OUT = {}
sweep = json.loads((RES / "power_sweep.json").read_text())
ghosts = {g["P_dbm"]: g for g in json.loads((RES / "ghosts.json").read_text())}
alpha = CFG.alpha_db_km / 4.343
LEFF = (1 - np.exp(-alpha * CFG.span_km)) / alpha


def detrend(x):
    t = np.arange(len(x))
    return x - np.polyval(np.polyfit(t, x, 1), t)


# ----------------------------------------------------------------------------- trace analysis
BAND = ss.butter(4, [300, 3000], "bandpass", fs=FS_SENSE, output="sos")
band = lambda x: ss.sosfilt(BAND, x - x[0])                              # causal, as a real-time detector


def analyse(P):
    d = dict(np.load(RES / f"trace_P{P:+.0f}.npz"))
    # the stored traces carry the vibration of the E2 run; rebuild them with the scenario in
    # experiments/common.py (exact: the vibration phase is additive, see isacfiber/link.py)
    theta = d["raw"] - d["vib"] - d["laser"]
    d["vib"] = vibration(d["t"], EVENTS)
    d["raw"] = theta + d["vib"] + d["laser"]
    d["clean_self"] = d["raw"] - d["pred_self"]
    t, vib, lp, raw, clean, rel = d["t"], d["vib"], d["laser"], d["raw"], d["clean_self"], d["rel"]
    truth = vib + lp
    er, ec = detrend(raw - truth), detrend(clean - truth)              # what XPM (and white noise) added
    step_raw = np.median(er[(t > 0.021) & (t < 0.030)]) - np.median(er[(t > 0.010) & (t < 0.0195)])
    step_cln = np.median(ec[(t > 0.021) & (t < 0.030)]) - np.median(ec[(t > 0.010) & (t < 0.0195)])
    m = t > 0.0205                                                      # after the add/drop, for tone residuals
    res = {"P_dbm": P,
           "ghost1300_raw_mrad": 1e3 * tone_amp(er[m], FS_SENSE, 1300.0), "ghost1300_clean_mrad": 1e3 * tone_amp(ec[m], FS_SENSE, 1300.0),
           "ghost2150_raw_mrad": 1e3 * tone_amp(er[m], FS_SENSE, 2150.0), "ghost2150_clean_mrad": 1e3 * tone_amp(ec[m], FS_SENSE, 2150.0),
           "step_raw_mrad": 1e3 * step_raw, "step_clean_mrad": 1e3 * step_cln,
           "rms_raw_mrad": 1e3 * np.std(er), "rms_clean_mrad": 1e3 * np.std(ec),
           "white_floor_mrad": 1e3 * np.std(np.diff(ec[m])) / np.sqrt(2)}
    # event detection on the causal 300-3000 Hz band: alarm when the short-time energy exceeds
    # 6 x its median over the trace (a CFAR-style detector)
    det = {}
    for name, x in (("raw", raw), ("clean", clean), ("truth", truth)):
        te, e, *_ = stft_energy(band(x), FS_SENSE, band=(300, 3000), win=128, hop=16)
        det[name] = detect_events(te, e, 6 * np.median(e), min_gap=0.006)
    res["events"] = {k: [[round(a * 1e3, 1), round(b * 1e3, 1)] for a, b in v] for k, v in det.items()}
    return res, d


AN = {}
DATA = {}
for P in sorted(ghosts):
    AN[P], DATA[P] = analyse(P)
OUT["traces"] = AN

# communication SNR with a realistic carrier-phase recovery (64-symbol data-aided window)
comm = []
for row in sweep:
    P = row["P_dbm"]
    dd = run_blocks(P, 40, CFG, seed=100, tag="sweep", verbose=False)
    a = symbols(dd)
    kern = fit_kernel(dd, blocks=range(20))
    s0 = np.mean([comm_snr_db(dd["rx"][b], a[b, K // 2], cpr_window=64) for b in range(20, 40)])
    s1 = np.mean([comm_snr_db(dd["rx"][b], a[b, K // 2], phase=kern.predict_fast(a[b], dd["rel"][b]), cpr_window=64) for b in range(20, 40)])
    comm.append({"P_dbm": P, "snr_lin": row["snr_lin_db"], "snr_cpr": s0, "snr_cpr_xpmc": s1, "snr_blockphase": row["snr_db"]})
OUT["comm"] = comm
print("comm", [(c["P_dbm"], round(c["snr_cpr"], 2), round(c["snr_cpr_xpmc"], 2)) for c in comm])

# ----------------------------------------------------------------------------- F1 trace
P = 3.0
d = DATA[P]
t, vib, lp, raw, clean, rel = d["t"] * 1e3, d["vib"], d["laser"], d["raw"], d["clean_self"], d["rel"]
hp = lambda x: highpass(x, FS_SENSE)
fig, ax = plt.subplots(3, 1, figsize=(13, 8.4), sharex=True, gridspec_kw={"height_ratios": [0.8, 1.1, 1.3]})
for ch, c, lab in ((1, MAG, "ch −50 GHz: 4 % pilot dither @ 1.30 kHz"), (3, AMBER, "ch +50 GHz: 2 % pilot dither @ 2.15 kHz"), (4, LIME, "ch +100 GHz: added to the line at 20 ms")):
    ax[0].plot(t, rel[:, ch], color=c, lw=1.3, label=lab)
ax[0].set_ylabel("neighbour power\n(× nominal)"); ax[0].legend(fontsize=9, loc="center right"); ax[0].set_ylim(-0.1, 1.25)
ax[0].set_title(f"What the sensing channel sees at {P:+.0f} dBm/ch — 5 × 32 GBd 16-QAM, 10 × 80 km, full split-step for every block")
er, ec = detrend(raw - vib - lp), detrend(clean - vib - lp)
ax[1].plot(t, 1e3 * (er - er[:10].mean()), color=RED, lw=1.1, label="phase written by the neighbours (XPM): measured − truth")
ax[1].plot(t, 1e3 * (ec - ec[:10].mean()), color=LIME, lw=1.1, label="left after self-calibrating cancellation")
ax[1].set_ylabel("phase error (mrad)"); ax[1].legend(fontsize=9, loc="upper left")
ins = ax[1].inset_axes([0.64, 0.06, 0.34, 0.40])
mz = (t > 40) & (t < 44)
ins.plot(t[mz], 1e3 * (er[mz] - er[mz].mean()), color=RED, lw=1); ins.plot(t[mz], 1e3 * (ec[mz] - ec[mz].mean()), color=LIME, lw=1)
ins.set_title("zoom 40–44 ms: the pilot-tone ghosts", fontsize=8.5, color=MUT); ins.tick_params(labelsize=7.5)
ax[2].plot(t, 1e3 * band(raw), color=RED, lw=0.9, label="measured, 300–3000 Hz band (no cancellation)")
ax[2].plot(t, 1e3 * band(clean), color=LIME, lw=1.0, label="after cancellation")
ax[2].plot(t, 1e3 * band(vib + lp), color=CYAN, lw=1.0, ls="--", label="truth: fibre vibration + laser noise")
ax[2].axvline(35, color=VIOLET, ls=":", lw=1); ax[2].text(35.3, 225, "real knock (200 mrad)", color=VIOLET, fontsize=9)
ax[2].text(20.3, 225, "add/drop transient", color=AMBER, fontsize=9)
ax[2].set_ylim(-260, 260)
ax[2].set_ylabel("phase (mrad)"); ax[2].set_xlabel("time (ms)"); ax[2].legend(fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False)
fig.tight_layout(); fig.savefig(A / "fig_trace.png", dpi=150); plt.close(fig)

# ----------------------------------------------------------------------------- F2 spectra
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
for ax, P in zip(axs, sorted(DATA)):
    d = DATA[P]
    for x, c, lab, lw in ((d["raw"], RED, "measured", 1.2), (d["clean_self"], LIME, "after cancellation", 1.4), (d["vib"] + d["laser"], CYAN, "truth (vibration + laser)", 1.0)):
        m_ = d["t"] > 0.0215                                         # after the add/drop step
        f, S = psd(hp(x)[m_], FS_SENSE, nperseg=256)
        ax.semilogy(f, S, color=c, lw=lw, label=lab)
    for f0, lab, c in ((420, "real hum\n420 Hz", CYAN), (1300, "ghost\n1.30 kHz", MAG), (2150, "ghost\n2.15 kHz", AMBER)):
        ax.axvline(f0, color=c, ls=":", lw=0.9)
        ax.text(f0 + 40, 2.5e-9, lab, color=c, fontsize=8.5)
    ax.set_xlim(60, 4000); ax.set_xlabel("frequency (Hz)"); ax.set_title(f"{P:+.0f} dBm per channel", pad=4)
axs[0].set_ylabel("phase PSD (rad²/Hz)"); axs[0].legend(fontsize=9, loc="upper right")
fig.suptitle("Sensing spectrum (21–51 ms): neighbours' pilot dithers appear as vibrations that are not there", color=TXT, fontweight="bold")
fig.tight_layout(); fig.savefig(A / "fig_spectrum.png", dpi=150); plt.close(fig)

# ----------------------------------------------------------------------------- F3 slow-XPM gain
Ps = np.array([r["P_dbm"] for r in sweep])
Pw = 1e-3 * 10 ** (Ps / 10)
meas = np.array([np.mean([r["H0_measured"][c] for c in (0, 1, 3, 4)]) for r in sweep])
spm = np.array([r["H0_measured"][2] for r in sweep])
kern = np.array([r["H0_kernel"] for r in sweep])
ana = 2 * CFG.gamma * LEFF * CFG.n_span * Pw
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))
ax[0].plot(Ps, ana, color=MUT, lw=6, alpha=0.4, label="2γ·Leff·N·P (formula)")
ax[0].plot(Ps, meas, "o", color=CYAN, ms=8, label="measured: +10 % step on a neighbour (XPM)")
ax[0].plot(Ps, spm, "s", color=AMBER, ms=6, label="measured: +10 % on the sensing channel itself (SPM)")
ax[0].plot(Ps, ana / 2, "--", color=RED, lw=1.2, label="γ·Leff·N·P (the textbook SPM value: 2× too small)")
ax[0].plot(Ps, kern.mean(1), "^", color=LIME, ms=7, label="self-calibrated kernel, 40 blocks (mean of 5 ch)")
for P in sorted(ghosts):
    ax[0].plot([P], [np.mean(ghosts[P]["H0_self"])], "*", color=MAG, ms=15, label="self-calibrated on the trace itself (1024 blocks)" if P == 0 else None)
ax[0].set_xlabel("launch power per channel (dBm)"); ax[0].set_ylabel("H(0): rad of phase per unit\nrelative power change")
ax[0].set_title("Slow XPM gain: how much phase a neighbour's power change writes"); ax[0].legend(fontsize=8.5, loc="upper left")
err = 100 * (kern - np.array([r["H0_measured"] for r in sweep])) / np.array([r["H0_measured"] for r in sweep])
for c, col in zip(range(K), [VIOLET, MAG, AMBER, CYAN, LIME]):
    ax[1].plot(Ps, err[:, c], "o-", color=col, lw=1.2, ms=5, label=f"ch {c - K // 2:+d} ({(c - K // 2) * 50:+d} GHz)")
for P in sorted(ghosts):
    meas_P = np.array(next(r for r in sweep if r["P_dbm"] == P)["H0_measured"])
    ax[1].plot([P] * K, 100 * (np.array(ghosts[P]["H0_self"]) - meas_P) / meas_P, "*", color=TXT, ms=11, label="trace self-fit (1024 blocks)" if P == 0 else None)
ax[1].axhline(0, color=MUT, lw=0.8); ax[1].set_xlabel("launch power per channel (dBm)"); ax[1].set_ylabel("kernel DC gain error (%)")
ax[1].set_title("Error of the self-calibrated gain vs the step measurement"); ax[1].legend(fontsize=8.5, ncol=2)
fig.tight_layout(); fig.savefig(A / "fig_xpm_gain.png", dpi=150); plt.close(fig)

# ----------------------------------------------------------------------------- F4 kernels
dtr = run_blocks(3.0, 1024, CFG, rel=DATA[3.0]["rel"], seed=7, tag="trace", verbose=False)
kt = fit_kernel(dtr, blocks=range(0, 1024, 4))
lags = np.arange(-kt.L, kt.L + 1)
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
dl = lambda df: CFG.D_ps_nm_km * CFG.span_km * CFG.n_span * (CFG.lam ** 2 / 299792458.0 * df * 1e9) * 1e-12 * CFG.baud   # walk-off in symbols
for c, col in zip(range(K), [VIOLET, MAG, AMBER, CYAN, LIME]):
    off = (c - K // 2)
    ax[0].plot(lags, 1e3 * kt.h[c], color=col, lw=1.1, label=f"ch {off:+d} ({off * 50:+d} GHz)" + (" = SPM" if off == 0 else ""))
    if off:
        w = dl(abs(off) * CFG.spacing)
        ax[0].axvspan(*(sorted([0, np.sign(-off) * w])), color=col, alpha=0.07)
ax[0].set_xlabel("lag (symbols)"); ax[0].set_ylabel("h[l] (mrad per unit power)")
ax[0].set_title("Learnt XPM kernels — shaded: walk-off D·L·Δλ over the whole link"); ax[0].legend(fontsize=8.5, ncol=2)
for c, col in zip(range(K), [VIOLET, MAG, AMBER, CYAN, LIME]):
    ax[1].plot(lags, np.cumsum(kt.h[c]), color=col, lw=1.4)
ax[1].axhline(np.mean(next(r for r in sweep if r["P_dbm"] == 3)["H0_measured"]), color=TXT, ls="--", lw=1)
ax[1].text(-kt.L + 10, np.mean(next(r for r in sweep if r["P_dbm"] == 3)["H0_measured"]) * 1.04, "step-measured H(0)", fontsize=9)
ax[1].set_xlabel("lag (symbols)"); ax[1].set_ylabel("cumulative sum → H(0)"); ax[1].set_title("Their sums give the slow-XPM gain")
fig.tight_layout(); fig.savefig(A / "fig_kernel.png", dpi=150); plt.close(fig)

# ----------------------------------------------------------------------------- F5 trade-off
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))
cp = np.array([c["P_dbm"] for c in comm])
ax[0].plot(cp, [c["snr_lin"] for c in comm], "--", color=MUT, label="linear (ASE only)")
ax[0].plot(cp, [c["snr_cpr"] for c in comm], "o-", color=CYAN, lw=2, label="with fibre nonlinearity (CPR, 64 symbols)")
ax[0].plot(cp, [c["snr_cpr_xpmc"] for c in comm], "s-", color=LIME, lw=1.4, label="+ the same kernel used per symbol")
ax[0].set_xlabel("launch power per channel (dBm)"); ax[0].set_ylabel("effective SNR of the sensing channel (dB)")
ax[0].set_title("Communication: SNR already falls above −4 dBm here"); ax[0].legend(fontsize=9)
m = 0.04
ax[1].semilogy(Ps, 1e3 * meas * m, "o-", color=RED, lw=2, label="ghost from a 4 % pilot, no cancellation (= H(0)·m)")
for P in sorted(AN):
    ax[1].semilogy([P], [AN[P]["ghost1300_clean_mrad"]], "*", color=LIME, ms=16, label="ghost left after cancellation (trace)" if P == 0 else None)
ax[1].set_ylim(0.3, None)
ax[1].axhline(20, color=CYAN, ls="--", lw=1); ax[1].text(-3.8, 23, "the real 420-Hz hum (20 mrad)", color=CYAN, fontsize=9)
ax[1].set_xlabel("launch power per channel (dBm)"); ax[1].set_ylabel("tone amplitude (mrad)")
ax[1].set_title("Sensing: ghosts grow with launch power, cancellation removes them"); ax[1].legend(fontsize=9, loc="lower right")
fig.tight_layout(); fig.savefig(A / "fig_tradeoff.png", dpi=150); plt.close(fig)

# ----------------------------------------------------------------------------- F6 when do ghosts matter? (semi-analytic)
pp = np.linspace(-4, 5, 91)
lw = np.logspace(-2, 3, 101)
slope = np.polyfit(1e-3 * 10 ** (Ps / 10), meas, 1)[0]                 # H(0) per watt
H0p = slope * 1e-3 * 10 ** (pp / 10)
supp = np.mean([AN[P]["ghost1300_clean_mrad"] / AN[P]["ghost1300_raw_mrad"] for P in AN])
f0, Tobs = 1300.0, 1.0
floor = lw[:, None] / (np.pi * f0 ** 2) * (1.5 / Tobs)                  # laser phase noise in a 1-s Hann bin
ghost = (H0p[None, :] * 0.04) ** 2 / 2
R0 = 10 * np.log10(ghost / floor)
R1 = 10 * np.log10(ghost * supp ** 2 / floor)
cmap = LinearSegmentedColormap.from_list("g", [PANEL, VIOLET, MAG, AMBER])
fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)
for ax, Rm, ttl in ((axs[0], R0, "without cancellation"), (axs[1], R1, f"with cancellation (measured residual {100 * supp:.0f} %)")):
    im = ax.pcolormesh(pp, lw, Rm, cmap=cmap, vmin=-20, vmax=40, shading="auto")
    cs = ax.contour(pp, lw, Rm, levels=[0, 10], colors=[TXT, LIME], linewidths=[1.2, 1.6])
    ax.clabel(cs, fmt={0: "visible (0 dB)", 10: "false alarm (10 dB)"}, fontsize=8)
    ax.set_yscale("log"); ax.set_xlabel("launch power per channel (dBm)"); ax.set_title(ttl, fontsize=11)
axs[0].set_ylabel("combined laser linewidth (Hz)")
fig.suptitle("How far a 4 % pilot dither at 1.3 kHz rises above the laser phase-noise floor (semi-analytic, slope from E1)", fontsize=11.5, color=TXT, fontweight="bold")
fig.colorbar(im, ax=axs, label="ghost-to-laser-floor ratio (dB), 1-s observation")
fig.savefig(A / "fig_map.png", dpi=150, bbox_inches="tight"); plt.close(fig)
OUT["map"] = {"H0_per_W": float(slope), "residual_fraction": float(supp)}

# ----------------------------------------------------------------------------- F7 detection
P = 3.0
d = DATA[P]
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.4), sharey=True)
for a_, (name, x, ttl) in zip(ax, (("raw", d["raw"], "measured"), ("clean", d["clean_self"], "after cancellation"))):
    te, e, f, Z = stft_energy(band(x), FS_SENSE, band=(300, 3000), win=128, hop=16)
    a_.pcolormesh(te * 1e3, f, 10 * np.log10(np.abs(Z) ** 2 + 1e-14), cmap=cmap, vmin=-90, vmax=-30, shading="auto")
    for s0, s1 in AN[P]["events"][name]:
        a_.axvspan(s0, s1, ymin=0.0, ymax=0.04, color=RED if name == "raw" else LIME)
        a_.text((s0 + s1) / 2, 2850, "alarm", ha="center", color=RED if name == "raw" else LIME, fontsize=9, fontweight="bold")
    a_.set_ylim(300, 3000); a_.set_xlabel("time (ms)"); a_.set_title(f"{ttl}: alarms at {', '.join(f'{s0:.0f}–{s1:.0f} ms' for s0, s1 in AN[P]['events'][name]) or 'none'}", fontsize=10.5)
ax[0].set_ylabel("frequency (Hz)")
fig.suptitle(f"Event detector (300–3000 Hz energy > 6 × median) at {P:+.0f} dBm — the only real event is the knock at 35 ms", color=TXT, fontweight="bold")
fig.tight_layout(); fig.savefig(A / "fig_detect.png", dpi=150); plt.close(fig)

# ----------------------------------------------------------------------------- F8 MATLAB check
mc = RES / "matlab_check.json"
if mc.exists():
    MM = json.loads(mc.read_text())
    MM = MM if isinstance(MM, list) else [MM]
    OUT["matlab"] = MM
    M0, M = MM[0], MM[-1]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.0), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    ax = axs[0]
    x = np.arange(len(M["tones_hz"]))
    ax.bar(x - 0.3, M["tone_truth_mrad"], 0.2, color=CYAN, label="truth (vibration + laser)")
    ax.bar(x - 0.1, M["tone_raw_mrad"], 0.2, color=RED, label="no cancellation")
    ax.bar(x + 0.1, M0["tone_clean_mrad"], 0.2, color=AMBER, label="cancelled, first fit")
    ax.bar(x + 0.3, M["tone_clean_mrad"], 0.2, color=LIME, label=f"cancelled, {M['iter']} refits")
    ax.set_xticks(x, [f"{f:.0f} Hz" + ("\n(real hum)" if f == 420 else "\n(ghost)") for f in M["tones_hz"]])
    ax.set_ylabel("tone amplitude after the step (mrad)")
    ax.set_title("tones, t > 8 ms", fontsize=10)
    ax.legend(fontsize=8)
    ax = axs[1]
    it = [m["iter"] for m in MM]
    dcs = np.array([m["dc"] for m in MM])
    for k in range(dcs.shape[1]):
        ax.plot(it, dcs[:, k], "o-", color=PAL[k % len(PAL)], label=f"ch {k}")
    ax.set_xlabel("decision refits"); ax.set_ylabel("kernel DC gain (rad per unit power)")
    ax.set_title("learnt XPM gain per channel", fontsize=10); ax.legend(fontsize=8, ncol=2)
    ax.set_xticks(it)
    ax = axs[2]
    ax.plot(it, [m["xpm_err_raw_mrad"] for m in MM], "s--", color=RED, label="no cancellation")
    ax.plot(it, [m["xpm_err_clean_mrad"] for m in MM], "o-", color=LIME, label="cancelled")
    ax.set_xlabel("decision refits"); ax.set_ylabel("rms(trace - truth) (mrad)")
    ax.set_title("XPM error left in the trace", fontsize=10); ax.legend(fontsize=8); ax.set_xticks(it)
    ax.set_ylim(0, None)
    fig.suptitle(f"isac_receiver.m in GNU Octave on {M['blocks']} exported blocks (+3 dBm); "
                 f"block phase vs Python {M['theta_rms_diff_vs_python_mrad']:.1f} mrad rms", fontsize=11)
    fig.tight_layout(); fig.savefig(A / "fig_matlab.png", dpi=150); plt.close(fig)

(RES / "analysis.json").write_text(json.dumps(OUT, indent=1, default=float))
print(json.dumps({P: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in a.items()} for P, a in AN.items()}, indent=1))
print("figures written")
