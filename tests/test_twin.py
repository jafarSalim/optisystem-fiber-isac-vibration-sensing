"""Checks of the physics and the signal processing (pytest tests/ ; ~1 min)."""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from isacfiber.link import Link, LinkConfig, QAM16
from isacfiber.dsp import XPMKernel, block_phase, comm_snr_db
from isacfiber.sensing import laser_phase, vibration, tone_amp

SMALL = LinkConfig(n_ch=3, n_sym=512, n_span=3, steps_per_span=60)


def test_vibration_phase_commutes_with_nonlinear_propagation():
    """A phase applied after span 1 of 3 equals the same phase added at the output (no ASE here:
    amplifier noise added after the vibration point is not rotated, it is only equal in law)."""
    from dataclasses import replace
    L = Link(replace(SMALL, ase=False))
    E0, _ = L.transmit(4.0, np.random.default_rng(0))
    a = L.propagate(E0.copy(), np.random.default_rng(1), phase_after_span=(1, 0.37))
    b = L.propagate(E0.copy(), np.random.default_rng(1)) * np.exp(1j * 0.37)
    assert np.max(np.abs(a - b)) / np.max(np.abs(b)) < 1e-9


def test_balanced_blocks_have_unit_mean_power():
    L = Link(SMALL)
    _, s = L.transmit(0.0, np.random.default_rng(3))
    assert np.allclose(np.mean(np.abs(s) ** 2, axis=1), 1.0)
    assert np.allclose(np.mean(np.abs(QAM16) ** 2), 1.0)


def test_linear_snr_matches_ase_formula():
    """ASE-only SNR = P / (N_span * ASE PSD * baud): the matched filter sees the ASE in one symbol bandwidth."""
    cfg = LinkConfig(n_ch=1, n_sym=1024, n_span=10, nonlinear=False)
    L = Link(cfg)
    rx, s = L.simulate_block(0.0, np.random.default_rng(5))
    snr = comm_snr_db(rx[0], s[0])
    expect = 10 * np.log10(1e-3 / (cfg.n_span * L.ase_psd * cfg.baud))
    assert abs(snr - expect) < 0.3, (snr, expect)


def test_slow_xpm_gain_matches_2_gamma_leff_n_p():
    """+10 % power on a neighbour shifts the centre-channel phase by 0.1 * 2*gamma*Leff*N*P."""
    cfg = LinkConfig(n_ch=3, n_sym=512, n_span=3, steps_per_span=60, ase=False)
    L = Link(cfg)
    th = []
    for rel in ([1, 1, 1], [1.1, 1, 1]):
        rx, s = L.simulate_block(2.0, np.random.default_rng(9), rel_power=rel)
        th.append(block_phase(rx[1], s[1]))
    alpha = cfg.alpha_db_km / 4.343
    leff = (1 - np.exp(-alpha * cfg.span_km)) / alpha
    expect = 0.1 * 2 * cfg.gamma * leff * cfg.n_span * 1e-3 * 10 ** 0.2
    assert abs((th[1] - th[0]) / expect - 1) < 0.03


def test_kernel_normal_equations_are_exact():
    rng = np.random.default_rng(0)
    N, K, Lk = 64, 3, 4
    a = rng.standard_normal((K, N)) + 1j * rng.standard_normal((K, N))
    h = rng.standard_normal((K, 2 * Lk + 1))
    kern = XPMKernel(K, L=Lk, ridge=0)
    P = kern._feats(a, np.ones(K))
    X = np.stack([np.roll(P[k], l) for k in range(K) for l in range(-Lk, Lk + 1)], 1)
    phi = X @ h.ravel()
    kern.accumulate(phi, a)
    assert np.allclose(kern.R, X.T @ X) and np.allclose(kern.r, X.T @ phi)
    kern.fit()
    assert np.allclose(kern.h, h, atol=1e-6)
    assert np.allclose(kern.dc, h.sum(1), atol=1e-6)


def test_laser_phase_is_a_wiener_process_with_the_right_variance():
    x = laser_phase(200000, 20e3, 10.0, np.random.default_rng(1))
    v = np.var(np.diff(x))
    assert abs(v / (2 * np.pi * 10 / 20e3) - 1) < 0.02


def test_tone_amplitude_estimator():
    t = np.arange(2048) / 20e3
    x = vibration(t, [{"kind": "tone", "f": 420.0, "amp": 0.02}]) + 0.3 * t
    assert abs(tone_amp(x, 20e3, 420.0) - 0.02) < 1e-4
