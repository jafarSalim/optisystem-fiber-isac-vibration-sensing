import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from isacfiber.link import LinkConfig  # noqa: E402

# the link used everywhere (also in the OptiSystem layout, optisystem/LAYOUT.md)
CFG = LinkConfig(n_ch=5, baud=32e9, spacing=50e9, sps=8, n_sym=2048, n_span=10, span_km=80,
                 steps_per_span=80, gamma=1.3, D_ps_nm_km=17, alpha_db_km=0.2, nf_db=5)
FS_SENSE = 20e3          # sensing samples per second (one block per sample)
RES = ROOT / "results"
RES.mkdir(exist_ok=True)


def save(name, obj):
    (RES / name).write_text(json.dumps(obj, indent=1))

# the sensing scenario of E2 (and the figures). Vibration and laser phase are block-constant
# phase factors that commute with propagation, so they are added after the split-step run.
PILOTS = [(1, 1300.0, 0.04), (3, 2150.0, 0.02)]        # (channel, dither Hz, depth)
ADDDROP = [(4, 0.020)]                                 # (channel, switched on at s)
EVENTS = [{"kind": "tone", "f": 420.0, "amp": 0.020},  # a 420-Hz hum, 20 mrad
          {"kind": "knock", "t0": 0.035, "f": 900.0, "amp": 0.200, "tau": 0.004}]   # a knock at 35 ms, 200 mrad
LINEWIDTH = 1.0                                        # combined Tx + LO laser linewidth, Hz
