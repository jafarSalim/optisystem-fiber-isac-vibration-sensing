"""E2 — ghost vibrations from neighbour power changes, and their cancellation.

A 51.2-ms sensing trace (1024 blocks at 20 kS/s) of the centre channel of the 5-channel line:
  true vibration on the fibre : a 420-Hz hum (20 mrad) + a knock at 35 ms (200 mrad, 900 Hz, tau 4 ms)
  neighbour channel 1 (-50 GHz) : channel-ID pilot dither, 4 % at 1.30 kHz
  neighbour channel 3 (+50 GHz) : channel-ID pilot dither, 2 % at 2.15 kHz
  neighbour channel 4 (+100 GHz): added to the line at 20 ms (off before)
  lasers: 1 Hz combined linewidth (Tx + LO)
Every block is propagated through the full split-step model with that block's channel powers.
The canceller is fitted on the trace's own blocks (intra-block fluctuations only), and also on a
separate 40-block calibration run, to show that both give the same answer.
"""
import sys
import numpy as np
from common import CFG, FS_SENSE, save, RES, PILOTS, ADDDROP, EVENTS, LINEWIDTH
from isacfiber.simulate import run_blocks
from isacfiber.sensing import (pilot_and_adddrop, vibration, laser_phase, block_phases, fit_kernel,
                               unwrap_with, highpass, psd, tone_amp, stft_energy, detect_events)

B = 1024
K = CFG.n_ch
powers = [float(x) for x in sys.argv[1:]] or [0.0, 3.0]

rel = pilot_and_adddrop(B, FS_SENSE, K, PILOTS, ADDDROP)
t = np.arange(B) / FS_SENSE
vib = vibration(t, EVENTS)
lp = laser_phase(B, FS_SENSE, LINEWIDTH, np.random.default_rng(11))
summary = []
for P in powers:
    d = run_blocks(P, B, CFG, rel=rel, seed=7, tag="trace")
    th = block_phases(d)
    kern_self = fit_kernel(d, blocks=range(0, B, 4))          # every 4th block is plenty
    kern_cal = fit_kernel(run_blocks(P, 40, CFG, seed=100, tag="sweep"))
    raw = unwrap_with(th, vib + lp)
    out = {"P_dbm": P, "H0_self": kern_self.dc.tolist(), "H0_cal": kern_cal.dc.tolist()}
    traces = {"t": t, "vib": vib, "laser": lp, "raw": raw, "rel": rel}
    for name, kern in (("self", kern_self), ("cal", kern_cal)):
        pred = rel @ kern.dc
        traces[f"clean_{name}"] = raw - pred
        traces[f"pred_{name}"] = pred
    # reference: what an ideal (XPM-free) sensor would see = vibration + laser + white residual
    hp = {k: highpass(traces[k], FS_SENSE) for k in ("raw", "clean_self", "clean_cal")}
    truth_hp = highpass(vib + lp, FS_SENSE)
    m = t > 0.004                                              # skip filter edge
    for k in hp:
        err = hp[k] - truth_hp
        out[f"rms_err_{k}_mrad"] = float(1e3 * np.sqrt(np.mean(err[m] ** 2)))
        out[f"tone420_{k}_mrad"] = tone_amp(hp[k][m], FS_SENSE, 420.0) * 1e3
        out[f"ghost1300_{k}_mrad"] = tone_amp(hp[k][m], FS_SENSE, 1300.0) * 1e3
        out[f"ghost2150_{k}_mrad"] = tone_amp(hp[k][m], FS_SENSE, 2150.0) * 1e3
    out["tone420_truth_mrad"] = tone_amp(truth_hp[m], FS_SENSE, 420.0) * 1e3
    summary.append(out)
    np.savez_compressed(RES / f"trace_P{P:+.0f}.npz", **traces)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
save("ghosts.json", summary)
