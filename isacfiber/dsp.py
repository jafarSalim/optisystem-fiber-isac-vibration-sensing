"""Receiver-side DSP for the sensing channel.

block_phase      data-aided phase of a block (the sensing sample)
XPMKernel        self-calibrating XPM/SPM kernel: learnt from *intra-block* phase fluctuations,
                 which vibration and laser phase noise never touch (both are constant inside a
                 block), then used to predict the *slow* XPM phase that neighbour power changes
                 (pilot-tone dithers, add/drop, bursts) write onto the sensing channel.
"""
import numpy as np
import scipy.fft as sfft


def block_phase(y, a):
    """Data-aided block phase: angle of sum(y * conj(a)). In a transponder `a` is the
    re-encoded post-FEC data (decision-directed with error-free decisions)."""
    return float(np.angle(np.sum(y * np.conj(a))))


def symbol_phase(y, a, theta):
    """Per-symbol phase relative to the block phase."""
    return np.angle(y * np.conj(a) * np.exp(-1j * theta))


def comm_snr_db(y, a, phase=None, cpr_window=None):
    """Effective SNR (EVM-based) after removing the block phase, an optional per-symbol phase
    (XPM prediction) and, if cpr_window is given, a data-aided sliding-window carrier-phase
    recovery over that many symbols (what a transponder's CPR tracks)."""
    th = block_phase(y, a)
    z = y * np.exp(-1j * th)
    if phase is not None:
        z = z * np.exp(-1j * phase)
    if cpr_window:
        w = np.ones(cpr_window)
        c = np.convolve(np.concatenate([z[-cpr_window:], z, z[:cpr_window]]) * np.conj(
            np.concatenate([a[-cpr_window:], a, a[:cpr_window]])), w, mode="same")[cpr_window:-cpr_window]
        z = z * np.exp(-1j * np.angle(c))
    g = np.real(np.sum(z * np.conj(a)) / np.sum(np.abs(a) ** 2))
    return 10 * np.log10(np.mean(np.abs(a) ** 2) / np.mean(np.abs(z / g - a) ** 2))


def _circ_xcorr(x, y):
    """r[l] = sum_n x[n] * y[n - l] (circular), via FFT."""
    return np.real(sfft.ifft(sfft.fft(x) * np.conj(sfft.fft(y))))


class XPMKernel:
    """phi_sc[n] ~= sum_k sum_{|l|<=L} h_k[l] * p_k[n - l]

    p_k[n] = rel_k * |a_k[n]|^2 is the power of channel k's symbol n (in units of the nominal
    launch power), as reported by the co-located receivers of the same WDM line (k = sensing
    channel itself gives the SPM part). Both sides are de-meaned per block before fitting, so
    the fit never sees the block-constant terms (vibration, laser phase, slow XPM). The slow XPM
    is then predicted from the kernel's DC gain H_k(0) = sum_l h_k[l]:
        phi_slow(block) = sum_k H_k(0) * mean_n(p_k[n]).
    """

    def __init__(self, n_ch, L=420, ridge=1e-3, bin=1):
        """L: kernel half-length in symbols. bin: lags are grouped in bins of this many symbols
        (piecewise-constant kernel), which cuts the number of unknowns by `bin` and the variance of
        the DC gain with it; the walk-off kernels are smooth on that scale."""
        self.n_ch, self.L, self.ridge, self.bin = n_ch, L, ridge, bin
        self.R = None
        self.r = None
        self.h = None

    def _feats(self, a_all, rel):
        p = np.abs(a_all) ** 2 * np.asarray(rel, float)[:, None]
        return p - p.mean(axis=1, keepdims=True)

    def accumulate(self, phi, a_all, rel=None):
        """Add one block. phi: per-symbol phase of the sensing channel (block mean removed)."""
        K, L = self.n_ch, self.L
        rel = np.ones(K) if rel is None else rel
        P = self._feats(a_all, rel)
        phi = phi - phi.mean()
        lags = np.arange(-L, L + 1)
        nl = len(lags)
        if self.R is None:
            self.R = np.zeros((K * nl, K * nl))
            self.r = np.zeros(K * nl)
        # cross-correlations between regressors: R[(k,l),(k',l')] = sum_n p_k[n-l] p_k'[n-l'] = c_kk'[l - l']
        for k in range(K):
            self.r[k * nl:(k + 1) * nl] += _circ_xcorr(phi, P[k])[lags % len(phi)]
            for k2 in range(k, K):
                c = _circ_xcorr(P[k2], P[k])           # c[m] = sum_n P[k2][n] P[k][n-m]
                d = lags[:, None] - lags[None, :]       # l - l'
                blk = c[d % len(phi)]                   # sum_n p_k[n-l] p_k2[n-l'] = c[l - l']
                self.R[k * nl:(k + 1) * nl, k2 * nl:(k2 + 1) * nl] += blk
                if k2 != k:
                    self.R[k2 * nl:(k2 + 1) * nl, k * nl:(k + 1) * nl] += blk.T

    def _binmat(self):
        nl = 2 * self.L + 1
        jb = (np.arange(nl)) // self.bin
        nb = jb.max() + 1
        S1 = np.zeros((nl, nb))
        S1[np.arange(nl), jb] = 1.0
        return np.kron(np.eye(self.n_ch), S1)

    def fit(self):
        S = self._binmat()
        R, r = S.T @ self.R @ S, S.T @ self.r
        A = R + self.ridge * np.trace(R) / len(R) * np.eye(len(R))
        self.h = (S @ np.linalg.solve(A, r)).reshape(self.n_ch, -1)
        return self

    @property
    def dc(self):
        return self.h.sum(axis=1)

    def predict_slow(self, rel_or_mean_power):
        """Slow XPM/SPM phase of a block from each channel's block-mean power (relative)."""
        return float(np.dot(self.dc, np.asarray(rel_or_mean_power, float)))

    def predict_fast(self, a_all, rel=None):
        """Per-symbol XPM/SPM phase inside a block (for communication-side cancellation)."""
        K, L = self.n_ch, self.L
        rel = np.ones(K) if rel is None else rel
        P = self._feats(a_all, rel)
        N = P.shape[1]
        out = np.zeros(N)
        for k in range(K):
            hk = np.zeros(N)
            hk[np.arange(-L, L + 1) % N] = self.h[k]
            out += np.real(sfft.ifft(sfft.fft(P[k]) * sfft.fft(hk)))
        return out
