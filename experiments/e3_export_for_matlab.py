"""E3 — export twin blocks in the isac_probe format and check the MATLAB/Octave receiver.

Writes N blocks of the received WDM field (the same scenario as E2: pilot dithers on the
neighbours, one add/drop at 6 ms, a 420-Hz hum, 1 Hz lasers) to cache/blocks_P+3/, in exactly
the .mat layout that optisystem/matlab/isac_probe.m writes inside OptiSystem
(blk.Signal, blk.Time, blk.CentralFrequency, blk.index). The vibration and laser phase are
applied to the field here, as isac_vibration.m does in OptiSystem.

Then run (Octave or MATLAB, from the repository root):
    octave --no-gui --eval "addpath('optisystem/matlab'); run_check('cache/blocks_P+3')"
"""
import sys
import numpy as np
import scipy.io as sio
from common import CFG, FS_SENSE, ROOT, save
from isacfiber.link import Link
from isacfiber.sensing import pilot_and_adddrop, vibration, laser_phase
from isacfiber.dsp import block_phase

P = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
B = int(sys.argv[2]) if len(sys.argv) > 2 else 384
K = CFG.n_ch
out = ROOT / "cache" / f"blocks_P{P:+.0f}"
out.mkdir(parents=True, exist_ok=True)
rel = pilot_and_adddrop(B, FS_SENSE, K, [(1, 1300.0, 0.04), (3, 2150.0, 0.02)], [(4, 0.006)])
t = np.arange(B) / FS_SENSE
vib = vibration(t, [{"kind": "tone", "f": 420.0, "amp": 0.020}])
lp = laser_phase(B, FS_SENSE, 1.0, np.random.default_rng(11))
link = Link(CFG)
rng = np.random.default_rng(21)
theta_py = []
for b in range(B):
    rx, syms, E = link.simulate_block(P, rng, rel_power=rel[b], return_field=True)
    E = E * np.exp(1j * (vib[b] + lp[b]))
    theta_py.append(block_phase(rx[K // 2] * np.exp(1j * (vib[b] + lp[b])), syms[K // 2]))
    blk = {"Signal": E[None, :].astype(np.complex128), "Time": (np.arange(CFG.n) / CFG.fs)[None, :],
           "CentralFrequency": 299792458.0 / CFG.lam, "index": b}
    sio.savemat(out / f"block_{b:05d}.mat", {"blk": blk}, do_compression=True)
    if (b + 1) % 64 == 0:
        print(f"exported {b + 1}/{B}", flush=True)
np.savez(out / "truth.npz", rel=rel, vib=vib, laser=lp, theta_py=np.array(theta_py), t=t)
sio.savemat(out / "truth.mat", {"rel": rel.T, "vib": vib, "laser": lp, "theta_py": np.array(theta_py), "t": t})
print("done", out)
