"""Run blocks of the link and cache what the receiver sees.

Each block is one short (64-128 ns) snapshot of the WDM line taken once per sensing sample
(every 1/fs_sense seconds). Slow neighbour power changes (pilot-tone dithers, add/drop) are
applied per block through `rel_schedule`, so their XPM is computed by the full split-step
model, not by a formula. Vibration and laser phase noise are block-constant phase factors that
commute with propagation; they are added afterwards in sensing.py.
"""
import hashlib
import json
import pathlib
import time
import numpy as np
from .link import Link, LinkConfig, QAM16

CACHE = pathlib.Path(__file__).resolve().parents[1] / "cache"


def _key(**kw):
    return hashlib.sha1(json.dumps(kw, sort_keys=True, default=str).encode()).hexdigest()[:16]


def run_blocks(p_dbm, n_blocks, cfg=None, rel=None, seed=0, tag="", verbose=True):
    """rel: None or array [n_blocks, n_ch] of per-block relative channel powers.

    Returns dict with
      sym_idx [B, K, N] int8   transmitted 16-QAM indices
      rx      [B, N]  c64      received sensing-channel samples (centre channel)
      rx_all  only if cfg.n_ch <= 3 (memory)
      rel     [B, K]
    Results are cached in cache/ keyed on all inputs.
    """
    cfg = cfg or LinkConfig()
    K = cfg.n_ch
    rel = np.ones((n_blocks, K)) if rel is None else np.asarray(rel, float)
    key = _key(p=p_dbm, B=n_blocks, cfg=cfg.to_dict(), rel=hashlib.sha1(rel.tobytes()).hexdigest(), seed=seed)
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{tag or 'run'}_{key}.npz"
    if f.exists():
        d = dict(np.load(f))
        return d
    link = Link(cfg)
    rng = np.random.default_rng(seed)
    N = cfg.n_sym
    idx = np.zeros((n_blocks, K, N), np.int8)
    rx = np.zeros((n_blocks, N), np.complex64)
    t0 = time.time()
    lut = {complex(v): i for i, v in enumerate(QAM16)}
    for b in range(n_blocks):
        r, s = link.simulate_block(p_dbm, rng, rel_power=rel[b])
        rx[b] = r[K // 2]
        # symbols -> indices
        idx[b] = np.argmin(np.abs(s[..., None] - QAM16[None, None, :]), axis=-1)
        if verbose and (b + 1) % max(1, n_blocks // 8) == 0:
            print(f"  [{tag}] P={p_dbm:+.1f} dBm block {b + 1}/{n_blocks}  {time.time() - t0:.0f}s", flush=True)
    out = dict(sym_idx=idx, rx=rx, rel=rel, p_dbm=np.float64(p_dbm), seed=np.int64(seed),
               cfg=np.array(json.dumps(cfg.to_dict())))
    np.savez_compressed(f, **out)
    return out


def symbols(d):
    return QAM16[d["sym_idx"].astype(int)]
