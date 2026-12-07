"""E1 — launch-power sweep.

For each launch power:
* communication SNR of the sensing channel, with and without the per-symbol XPM/SPM
  cancellation that the same kernel provides (kernel fitted on blocks 0-19, tested on 20-39);
* the slow-XPM gain H_k(0) (rad of sensing-channel phase per unit relative power of channel k)
  measured three ways:
    measured  : +10 % power step on channel k, same data and noise (same seed), block-phase change / 0.1
    kernel    : DC gain of the self-calibrating kernel (fitted on intra-block fluctuations only)
    analytic  : 2*gamma*Leff*N*P (XPM) or gamma*Leff*N*P (SPM), with the nominal link parameters
"""
import numpy as np
from common import CFG, save
from dataclasses import replace
from isacfiber.simulate import run_blocks, symbols
from isacfiber.sensing import block_phases, fit_kernel
from isacfiber.dsp import comm_snr_db, block_phase

POWERS = [-4, -2, 0, 1, 2, 3, 4, 5]
K = CFG.n_ch
alpha = CFG.alpha_db_km / 4.343
Leff = (1 - np.exp(-alpha * CFG.span_km)) / alpha                   # km
out = []
for P in POWERS:
    d = run_blocks(P, 40, CFG, seed=100, tag="sweep")
    a = symbols(d)
    kern = fit_kernel(d, blocks=range(20))
    snr0, snr1 = [], []
    for b in range(20, 40):
        y, s = d["rx"][b], a[b, K // 2]
        snr0.append(comm_snr_db(y, s))
        snr1.append(comm_snr_db(y, s, phase=kern.predict_fast(a[b], d["rel"][b])))
    lin = run_blocks(P, 6, replace(CFG, nonlinear=False), seed=100, tag="lin")
    al = symbols(lin)
    snr_lin = np.mean([comm_snr_db(lin["rx"][b], al[b, K // 2]) for b in range(6)])
    # step measurements
    base = run_blocks(P, 20, CFG, seed=200, tag="step")
    th0 = block_phases(base)
    meas = {}
    for ch in range(K):
        rel = np.ones((20, K)); rel[:, ch] = 1.1
        st = run_blocks(P, 20, CFG, rel=rel, seed=200, tag="step")
        dth = np.angle(np.exp(1j * (block_phases(st) - th0)))
        meas[ch] = (float(np.mean(dth) / 0.1), float(np.std(dth) / 0.1 / np.sqrt(20)))
    Pw = 1e-3 * 10 ** (P / 10)
    ana = [(1 if ch == K // 2 else 2) * CFG.gamma * Leff * CFG.n_span * Pw for ch in range(K)]
    row = dict(P_dbm=P, snr_lin_db=float(snr_lin), snr_db=float(np.mean(snr0)), snr_xpmc_db=float(np.mean(snr1)),
               H0_measured=[meas[c][0] for c in range(K)], H0_measured_se=[meas[c][1] for c in range(K)],
               H0_kernel=kern.dc.tolist(), H0_analytic=ana)
    out.append(row)
    print(f"P={P:+d}  SNR lin {snr_lin:.2f}  NL {np.mean(snr0):.2f}  +XPMC {np.mean(snr1):.2f} | H0 meas "
          + " ".join(f"{meas[c][0]:.3f}" for c in range(K)) + " | kernel " + " ".join(f"{x:.3f}" for x in kern.dc)
          + " | analytic " + " ".join(f"{x:.3f}" for x in ana), flush=True)
    save("power_sweep.json", out)
