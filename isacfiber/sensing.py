"""Turn cached blocks into a vibration-sensing trace, add vibration and laser phase noise,
cancel the slow XPM, and analyse the result."""
import numpy as np
import scipy.signal as ss
from .dsp import block_phase, symbol_phase, XPMKernel
from .simulate import symbols


# ----------------------------------------------------------------------------- inputs
def laser_phase(n, fs, linewidth_hz, rng):
    """Combined transmitter + local-oscillator phase noise sampled at fs: a Wiener process with
    increment variance 2*pi*linewidth/fs (Lorentzian line). One-sided PSD = linewidth/(pi f^2)."""
    if linewidth_hz <= 0:
        return np.zeros(n)
    return np.cumsum(rng.standard_normal(n) * np.sqrt(2 * np.pi * linewidth_hz / fs))


def vibration(t, events):
    """events: list of dicts
       {"kind": "tone", "f": Hz, "amp": rad}
       {"kind": "knock", "t0": s, "f": Hz, "amp": rad, "tau": s}
    Vibration is the fibre strain phase at the vibration point; it is common to every channel."""
    v = np.zeros_like(t)
    for e in events:
        if e["kind"] == "tone":
            v += e["amp"] * np.sin(2 * np.pi * e["f"] * t + e.get("ph", 0.0))
        elif e["kind"] == "knock":
            m = t >= e["t0"]
            tt = t[m] - e["t0"]
            v[m] += e["amp"] * np.exp(-tt / e["tau"]) * np.sin(2 * np.pi * e["f"] * tt)
    return v


def pilot_and_adddrop(n_blocks, fs, n_ch, pilots=(), adddrop=()):
    """Per-block relative power of each channel.
    pilots : (channel, freq Hz, modulation depth m)  -> rel = 1 + m sin(2 pi f t)
    adddrop: (channel, t_on s)                        -> rel = 0 before t_on, 1 after"""
    t = np.arange(n_blocks) / fs
    rel = np.ones((n_blocks, n_ch))
    for ch, f, m in pilots:
        rel[:, ch] *= 1 + m * np.sin(2 * np.pi * f * t)
    for ch, t_on in adddrop:
        rel[t < t_on, ch] = 0.0
    return rel


# ----------------------------------------------------------------------------- receiver
def block_phases(d):
    """Measured block phase of the sensing channel for every block (radians, wrapped)."""
    a = symbols(d)
    K = a.shape[1]
    return np.array([block_phase(d["rx"][b], a[b, K // 2]) for b in range(len(d["rx"]))])


def fit_kernel(d, L=420, ridge=1e-3, blocks=None):
    """Self-calibrating XPM kernel from intra-block phase fluctuations of the cached blocks."""
    a = symbols(d)
    K = a.shape[1]
    kern = XPMKernel(K, L=L, ridge=ridge)
    for b in (range(len(d["rx"])) if blocks is None else blocks):
        y = d["rx"][b]
        th = block_phase(y, a[b, K // 2])
        kern.accumulate(symbol_phase(y, a[b, K // 2], th), a[b], d["rel"][b])
    return kern.fit()


def unwrap_with(theta, extra):
    """Add slow phases (vibration, laser) to the wrapped NL block phase and unwrap."""
    return np.unwrap(np.angle(np.exp(1j * (theta + extra))))


def highpass(x, fs, fc=60.0, order=4):
    sos = ss.butter(order, fc, "highpass", fs=fs, output="sos")
    return ss.sosfiltfilt(sos, x)


def psd(x, fs, nperseg=512):
    f, P = ss.welch(x - x.mean(), fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend="linear")
    return f, P


def tone_amp(x, fs, f0):
    """Least-squares amplitude of a sinusoid at f0 (after removing a linear trend)."""
    t = np.arange(len(x)) / fs
    A = np.stack([np.sin(2 * np.pi * f0 * t), np.cos(2 * np.pi * f0 * t), np.ones_like(t), t], 1)
    c, *_ = np.linalg.lstsq(A, x, rcond=None)
    return float(np.hypot(c[0], c[1]))


def stft_energy(x, fs, band=(100, 4000), win=256, hop=64):
    """Band energy in sliding windows (for event detection)."""
    f, t, Z = ss.stft(x, fs=fs, nperseg=win, noverlap=win - hop, boundary=None, padded=False)
    m = (f >= band[0]) & (f <= band[1])
    return t, np.sum(np.abs(Z[m]) ** 2, axis=0), f, Z


def detect_events(t, e, thr, min_gap=0.004):
    """Contiguous runs above threshold, merged if closer than min_gap. Returns [(t_start, t_end)]."""
    above = e > thr
    ev, start = [], None
    for ti, a in zip(t, above):
        if a and start is None:
            start = ti
        if not a and start is not None:
            ev.append([start, ti])
            start = None
    if start is not None:
        ev.append([start, t[-1]])
    merged = []
    for s, e_ in ev:
        if merged and s - merged[-1][1] < min_gap:
            merged[-1][1] = e_
        else:
            merged.append([s, e_])
    return [tuple(x) for x in merged]
