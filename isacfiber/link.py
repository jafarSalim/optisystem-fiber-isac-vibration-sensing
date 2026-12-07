"""WDM coherent fiber link: transmitter, split-step Fourier fiber model with EDFAs, receiver front end.

Single polarisation, 16-QAM, root-raised-cosine pulses. The model is the same one the
OptiSystem layout in optisystem/ builds; it is kept small enough to run on a laptop.

Physics notes
-------------
* A vibration at one point of the fibre multiplies the *whole* optical field by exp(j*phi_v(t)).
  Inside one simulated block (a few hundred ns) phi_v is constant, and a constant phase factor
  commutes with both dispersion and the Kerr term (|E|^2 does not change). The vibration phase
  therefore appears *additively* on every channel at the receiver, which lets us simulate the
  expensive nonlinear propagation once per block and add any vibration afterwards (see
  sensing.py). tests/test_twin.py checks this numerically.
* Laser phase noise is a slow random walk (Lorentzian linewidth); it is constant inside a block
  and is added between blocks, also in sensing.py.
"""
from dataclasses import dataclass, field, asdict
import numpy as np
import scipy.fft as sfft

C = 299792458.0
H = 6.62607015e-34


@dataclass
class LinkConfig:
    n_ch: int = 5                 # WDM channels, centre one is the sensing channel
    baud: float = 32e9
    spacing: float = 50e9
    sps: int = 8                  # samples per symbol of the *whole* WDM simulation
    n_sym: int = 4096             # symbols per block
    rolloff: float = 0.1
    n_span: int = 10
    span_km: float = 80.0
    alpha_db_km: float = 0.2
    D_ps_nm_km: float = 17.0
    gamma: float = 1.3            # 1/W/km
    nf_db: float = 5.0
    lam: float = 1550e-9
    steps_per_span: int = 40      # split-step, log-distributed (denser where the power is high)
    rrc_span: int = 64            # RRC filter length in symbols
    nonlinear: bool = True
    ase: bool = True

    @property
    def fs(self):
        return self.baud * self.sps

    @property
    def n(self):
        return self.n_sym * self.sps

    def to_dict(self):
        return asdict(self)


def qam16():
    a = np.array([-3, -1, 1, 3], float)
    pts = (a[:, None] + 1j * a[None, :]).ravel()
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


QAM16 = qam16()


def rrc_freq(f, baud, beta):
    """Root-raised-cosine *frequency* response (amplitude), unit energy per symbol."""
    T = 1 / baud
    af = np.abs(f)
    f1, f2 = (1 - beta) / (2 * T), (1 + beta) / (2 * T)
    Hf = np.zeros_like(af)
    Hf[af <= f1] = 1
    m = (af > f1) & (af <= f2)
    Hf[m] = np.sqrt(0.5 * (1 + np.cos(np.pi * T / beta * (af[m] - f1))))
    return Hf


class Link:
    def __init__(self, cfg: LinkConfig):
        self.cfg = cfg
        c = cfg
        self.f = sfft.fftfreq(c.n, 1 / c.fs)
        self.t = np.arange(c.n) / c.fs
        self.offsets = (np.arange(c.n_ch) - c.n_ch // 2) * c.spacing
        self.H_rrc = rrc_freq(self.f, c.baud, c.rolloff)
        beta2 = -c.D_ps_nm_km * 1e-6 * c.lam ** 2 / (2 * np.pi * C)   # s^2/m
        self.beta2 = beta2
        self.alpha = c.alpha_db_km / 4.343 / 1e3                      # 1/m (power)
        self.gamma = c.gamma / 1e3                                     # 1/W/m
        L = c.span_km * 1e3
        # log-distributed step boundaries: small steps at the span input where power is high
        u = np.linspace(0, 1, c.steps_per_span + 1)
        z = -np.log(1 - u * (1 - np.exp(-self.alpha * L))) / self.alpha
        self.dz = np.diff(z)
        self.L = L
        self.G = np.exp(self.alpha * L)                               # amplifier gain (power)
        nsp = 10 ** (c.nf_db / 10) / 2 * self.G / (self.G - 1)
        nu = C / c.lam
        self.ase_psd = (self.G - 1) * nsp * H * nu                    # W/Hz, one polarisation

    # ------------------------------------------------------------------ transmitter
    def transmit(self, p_ch_dbm, rng, rel_power=None, balanced=True):
        """Return (field, symbols[n_ch, n_sym]).

        p_ch_dbm   nominal launch power per channel
        rel_power  optional per-channel power factor for this block (pilot-tone dither, add/drop)
        balanced   every 16-QAM point appears exactly n_sym/16 times in each block, so the block
                   mean of |a|^2 is exactly 1. A real receiver averages ~1e3 blocks per sensing
                   sample, which washes out the block-to-block power noise of random data; the
                   balanced block reproduces that without simulating every block. Intra-block
                   statistics are unchanged (a random permutation).
        """
        c = self.cfg
        P = 1e-3 * 10 ** (p_ch_dbm / 10)
        if balanced:
            base = np.repeat(QAM16, c.n_sym // 16)
            syms = np.stack([rng.permutation(base) for _ in range(c.n_ch)])
        else:
            syms = QAM16[rng.integers(0, 16, size=(c.n_ch, c.n_sym))]
        rel = np.ones(c.n_ch) if rel_power is None else np.asarray(rel_power, float)
        E = np.zeros(c.n, complex)
        for k in range(c.n_ch):
            up = np.zeros(c.n, complex)
            up[:: c.sps] = syms[k]
            # pulse shaping in frequency. mean|H|^2 over the grid is 1/sps and the impulse train
            # has one symbol every sps samples, so a factor sps gives unit average power
            x = sfft.ifft(sfft.fft(up) * self.H_rrc) * c.sps
            E += np.sqrt(P * rel[k]) * x * np.exp(2j * np.pi * self.offsets[k] * self.t)
        return E, syms

    # ------------------------------------------------------------------ fibre
    def propagate(self, E, rng, phase_after_span=None):
        """Split-step propagation over all spans. phase_after_span=(i, phi) multiplies the field by
        exp(j*phi) after span i (a vibration at that point), like isac_vibration.m in OptiSystem."""
        c = self.cfg
        w = 2 * np.pi * self.f
        Edisp = {dz: np.exp(1j * self.beta2 / 2 * w ** 2 * dz) for dz in np.unique(np.round(self.dz, 6))}
        dz_keys = np.round(self.dz, 6)
        for span in range(c.n_span):
            A = sfft.fft(E, workers=-1)
            for dz, key in zip(self.dz, dz_keys):
                # symmetric-ish: linear step, then nonlinear step with effective length
                A = A * Edisp[key]
                E = sfft.ifft(A, workers=-1)
                E = E * np.exp(-self.alpha / 2 * dz)
                if c.nonlinear:
                    leff = (1 - np.exp(-self.alpha * dz)) / self.alpha
                    E = E * np.exp(1j * self.gamma * np.abs(E) ** 2 * leff / np.exp(-self.alpha * dz))
                A = sfft.fft(E, workers=-1)
            E = sfft.ifft(A, workers=-1) * np.sqrt(self.G)
            if c.ase:
                s2 = self.ase_psd * c.fs                                  # variance over the sim bandwidth
                E = E + np.sqrt(s2 / 2) * (rng.standard_normal(c.n) + 1j * rng.standard_normal(c.n))
            if phase_after_span is not None and phase_after_span[0] == span:
                E = E * np.exp(1j * phase_after_span[1])
        return E

    # ------------------------------------------------------------------ receiver front end
    def receive(self, E, k, p_ch_dbm):
        """Down-convert channel k, compensate the total chromatic dispersion, matched filter,
        sample at the symbol centres, normalise to unit average power (by the launch power)."""
        c = self.cfg
        P = 1e-3 * 10 ** (p_ch_dbm / 10)
        x = E * np.exp(-2j * np.pi * self.offsets[k] * self.t)
        X = sfft.fft(x, workers=-1)
        Ltot = c.n_span * self.L
        X = X * np.exp(-1j * self.beta2 / 2 * (2 * np.pi * self.f) ** 2 * Ltot) * self.H_rrc
        y = sfft.ifft(X, workers=-1)[:: c.sps]          # raised-cosine peak = 1 with the tx scaling
        return y / np.sqrt(P)

    def simulate_block(self, p_ch_dbm, rng, rel_power=None, balanced=True, return_field=False):
        E0, syms = self.transmit(p_ch_dbm, rng, rel_power, balanced)
        E1 = self.propagate(E0, rng)
        rx = np.stack([self.receive(E1, k, p_ch_dbm) for k in range(self.cfg.n_ch)])
        if return_field:
            return rx, syms, E1
        return rx, syms
