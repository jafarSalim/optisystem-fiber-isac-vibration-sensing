<p align="center">
  <img src="assets/hero.svg" alt="Vibration sensing on live 16-QAM channels" width="100%"/>
</p>

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-19e3ff?style=flat-square">
  <img alt="optisystem" src="https://img.shields.io/badge/OptiSystem-MATLAB%20co--sim-9d7bff?style=flat-square">
  <img alt="octave" src="https://img.shields.io/badge/checked%20in-GNU%20Octave%208.4-ff3ea5?style=flat-square">
  <img alt="tests" src="https://img.shields.io/badge/tests-7%20passing-8cff5a?style=flat-square">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-ffc23d?style=flat-square">
</p>

# Fibre ISAC: vibration sensing on live coherent channels, without the XPM ghosts

A coherent transponder already measures the optical phase of its channel thousands of times a
second, because carrier-phase recovery has to track it. A cable that is knocked, dug near or
shaken by traffic changes that phase, so the transponder can work as a vibration sensor while it
carries data. Field trials have shown this. This repository is about a problem those trials leave
open:

> **On a loaded WDM line the other channels also write phase onto yours.** Through cross-phase
> modulation (XPM), every change of a neighbour's power (a channel-ID pilot dither, an amplifier
> transient, a wavelength being added or dropped) shifts the sensing channel's phase. To the
> sensor this looks exactly like a vibration. These are **ghost vibrations**: tones and steps
> that are not on the cable.

What is here:

1. a **split-step digital twin** of a 5 × 32 GBd 16-QAM line over 10 × 80 km, with full
   nonlinear propagation for every sensing sample (`isacfiber/`);
2. a measurement of how strong the ghosts are: the **slow-XPM gain is 2γ·L<sub>eff</sub>·N·P**
   for neighbours *and* for the channel's own power (the textbook SPM value is half of that);
3. a **self-calibrating XPM canceller**. It learns the neighbours' phase kernels from the
   *intra-block* fluctuations of the traffic itself, so it needs no quiet period and no test
   signal, and it then removes the slow ghosts using only the neighbours' power readings;
4. an **OptiSystem build** (layout and MATLAB co-simulation components) and a **MATLAB
   receiver** that processes OptiSystem's blocks. That receiver was run in GNU Octave on blocks
   exported by the twin in the probe's exact format.

<p align="center"><img src="assets/demo.gif" alt="sliding view of the sensing trace" width="92%"/></p>

*A neighbour is added to the line at 20 ms, and the raw sensor raises an alarm (red). The real
knock at 35 ms is missed in the raw trace and found after cancellation (green).*

---

## Contents

- [Results at a glance](#results-at-a-glance)
- [The idea](#the-idea)
- [The digital twin](#the-digital-twin)
- [Experiments and figures](#experiments-and-figures)
- [The OptiSystem build and the MATLAB receiver](#the-optisystem-build-and-the-matlab-receiver)
- [Run it](#run-it)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Prior work and what is new here](#prior-work-and-what-is-new-here)

## Results at a glance

All numbers are from the twin: single polarisation, 5 channels on a 50 GHz grid, 800 km, sensing
at 20 kS/s (one 2048-symbol block per sample). They are reproduced by `experiments/run_all.sh`
and stored in `results/`.

| | 0 dBm/ch | +3 dBm/ch |
|---|---|---|
| slow-XPM gain H(0), measured with a +10 % step | 0.55 rad | 1.10 rad |
| 2γ·L<sub>eff</sub>·N·P (formula) | 0.55 rad | 1.10 rad |
| ghost of a 4 % pilot dither at 1.3 kHz: raw → cancelled | 22.2 → **0.99** mrad | 44.3 → **2.6** mrad |
| ghost of a 2 % pilot dither at 2.15 kHz: raw → cancelled | 11.0 → **0.17** mrad | 21.9 → **0.19** mrad |
| phase step when a neighbour is added: raw → cancelled | 382 → **18.5** mrad | 765 → **36.5** mrad |
| rms XPM error in the 51 ms trace: raw → cancelled | 145 → **7.6** mrad | 289 → **15.1** mrad |
| event detector, raw trace | knock found **plus** a false alarm at 20 ms | false alarm at 19–23 ms, **knock missed** |
| event detector, after cancellation | knock only (same as on the truth) | knock only (same as on the truth) |

The real 420 Hz hum (20 mrad) on the fibre sits between those two ghost levels. Without
cancellation, at +3 dBm a 4 % pilot dither on one neighbour produces a "vibration" twice as
large as the real one.

**MATLAB receiver in Octave** (384 exported blocks, +3 dBm, blind decisions with no knowledge
of the data): its block phase agrees with the twin within 6.9 mrad rms. After three decision
refits the learnt gains are 0.87–0.99 rad (0.70 for the channel that is off for the first 6 ms), against 1.0–1.12 rad from a data-aided fit on the same blocks. The 1.3 kHz ghost drops from 48 to
9.8 mrad, the 2.15 kHz ghost from 18.6 to 2.0 mrad, and the real hum is kept (15.1 mrad, truth
16.8). This is weaker than the twin's result. See [the MATLAB section](#the-matlab-receiver-on-exported-blocks)
for why.

## The idea

### Where the ghosts come from

The sensing channel's phase after the link is

```
θ(t) = φ_vib(t) + φ_laser(t) + Σ_k  h_k ∗ P_k(t)  + noise
```

The last term is XPM (and SPM for k = own channel). `P_k(t)` is the instantaneous power of
channel k and `h_k` is a kernel. Its width is set by the walk-off between the channels, D·L·Δλ:
about ±175 symbols for ±50 GHz and ±350 symbols for ±100 GHz over 800 km. It splits naturally
into two parts:

* **fast XPM**: symbol-to-symbol power fluctuations of 16-QAM. This is the usual nonlinear phase
  noise, and the block average hides most of it;
* **slow XPM**: changes of a neighbour's *average* power. These are pilot dithers (a few % at
  kHz rates, used for channel identification), amplifier transients and add/drop. The slow part
  passes straight through the block average, with gain `H_k(0) = Σ h_k`.

`H_k(0)` is the number that matters. In the twin it is **2γ·L<sub>eff</sub>·N·P for every
channel, including the channel's own power** (`fig_xpm_gain.png`). For a neighbour the factor 2
is the usual XPM factor. For the channel's own power, the textbook SPM factor is 1. After
800 km of dispersion, however, a power change of a heavily dispersed signal acts on itself like
an incoherent "neighbour", so it also gets the factor 2. The step measurements agree with
2γ·L<sub>eff</sub>·N·P within about 1 % at every power from −4 to +5 dBm.

### Why a self-calibrating kernel works

The vibration and the laser phase are constant inside one block (64 ns). The fast XPM is not:
inside a block, the phase of each symbol follows the neighbours' symbol powers through `h_k`.
So the kernel can be fitted by least squares **on the intra-block fluctuations only**:

```
φ_n − mean(φ)  ≈  Σ_k Σ_l h_k[l] · (|a_k[n−l]|² − mean)        per block, ridge-regularised
```

Here `φ_n` is the decision-directed phase of symbol n and `a_k` are the symbols of every channel
(a multi-channel receiver or the line card has them). Nothing in this regression can see a
vibration, so it can run on live traffic at any time. Its DC gain `Σ_l h_k[l]` is the slow-XPM
gain. Cancelling the ghosts then only needs each neighbour's *average* power per block (from the
channel monitor or the receivers):

```
θ_clean(b) = θ(b) − Σ_k H_k(0) · P̄_k(b)
```

The fit uses normal equations built from circular cross-correlations (FFT), with lags ±420
symbols and an optional bin size for the taps. `tests/test_twin.py` checks that these equations
are exactly those of the explicit design matrix.

## The digital twin

`isacfiber/link.py`: transmitter → split-step Fourier fibre with EDFAs → coherent front end.

| | |
|---|---|
| channels | 5 × 32 GBd 16-QAM, 50 GHz grid, RRC roll-off 0.1, centre channel senses |
| simulation | 8 samples/symbol over the whole WDM band (256 GS/s), 2048 symbols per block |
| fibre | 10 × 80 km SSMF, 0.2 dB/km, D = 17 ps/nm/km, γ = 1.3 /W/km |
| steps | 80 per span, log-spaced (chosen from a step-count convergence check) |
| amplifiers | EDFA 16 dB gain, NF 5 dB, ASE added after every span |
| receiver | per-channel down-conversion, CD compensation, RRC matched filter, symbol sampling |
| sensing | block phase of the centre channel (one block = one sample at 20 kS/s) |
| laser | Wiener phase, 1 Hz combined linewidth (see limitations) |
| vibration | block-constant phase, added after propagation (it commutes with the NLSE; tested) |

Every sensing sample is a **separate full split-step run** with that block's channel powers:
1024 nonlinear propagations for one 51 ms trace. Runs are cached in `cache/`.

`tests/test_twin.py` (7 tests, < 1 s):

* a block-constant phase commutes with propagation (no ASE);
* balanced 16-QAM blocks have exactly the nominal mean power;
* the linear SNR matches the ASE formula;
* the slow-XPM gain is 2γ·L<sub>eff</sub>·N·P within 3 %;
* the FFT normal equations equal the explicit design matrix;
* the laser phase variance follows 2π·Δν·t;
* the tone estimator returns the right amplitude.

## Experiments and figures

| script | what it does |
|---|---|
| `experiments/e1_power_sweep.py` | power sweep from −4 to +5 dBm: comm SNR, H(0) measured by a step, from the kernel, and from the formula |
| `experiments/e2_ghosts.py` | 51.2 ms traces at 0 and +3 dBm with pilots, add/drop, hum and knock; kernel fitted on the trace itself and on a separate 40-block run |
| `experiments/e3_export_for_matlab.py` | 384 blocks in the `isac_probe.m` format for the MATLAB receiver |
| `optisystem/matlab/run_check.m` | the MATLAB receiver on those blocks, with 0–3 decision refits (about 2 min per pass in Octave) |
| `figures/make_figures.py`, `figures/make_gif.py` | every figure and the GIF from `results/` (about 2 min) |

The whole chain takes about an hour on a 2-core machine; every split-step run is cached.

### F1: what the sensing channel sees

![trace](assets/fig_trace.png)

Top: the neighbours' powers (two pilot dithers, one channel added at 20 ms). Middle: the phase
the neighbours write onto the sensing channel (measured minus truth). A linear trend is
removed, which is why the step looks like a sawtooth. In green is what is left after
cancellation. Bottom: the 300–3000 Hz band, where an event detector would look. The add/drop
transient is larger than the real knock, and the pilot ghosts are everywhere.

### F2: ghosts in the spectrum

![spectrum](assets/fig_spectrum.png)

After the add/drop (21–51 ms), the two pilot dithers appear as clean spectral lines at 1.3 and
2.15 kHz. They are 6 dB stronger at +3 dBm than at 0 dBm, as H(0) ∝ P predicts. After
cancellation the measured spectrum lies on the truth.

### F3: the slow-XPM gain

![xpm gain](assets/fig_xpm_gain.png)

Left: H(0) measured with a +10 % power step on each channel (same data, same noise, so the
difference is pure XPM/SPM). It follows 2γ·L<sub>eff</sub>·N·P for neighbours and for the
channel itself, so the dashed textbook SPM value is 2× too small. Right: the error of the
self-calibrated gain. With 40 blocks it is −14 % to +9 % (worst at −4 dBm, where the XPM is
weakest compared with ASE). Fitted on the 1024-block trace itself, it is within −5 % to +2 %.

### F4: the learnt kernels

![kernels](assets/fig_kernel.png)

The kernels learnt from traffic. They span the walk-off window D·L·Δλ (shaded): ±50 GHz
neighbours reach ±175 symbols, ±100 GHz neighbours ±350 symbols, and the sign follows which
side of the sensing channel they are on. The own-channel (SPM) kernel is a sharp peak with
dispersive wings. The cumulative sums (right) end at the step-measured H(0).

### F5: communication vs sensing

![tradeoff](assets/fig_tradeoff.png)

Left: effective SNR of the sensing channel (EVM after a 64-symbol carrier-phase recovery). In
this single-polarisation line the SNR already falls above −4 dBm. **Using the same kernel per
symbol to cancel fast XPM does not help communication: it costs 0.3–0.5 dB.** The CPR already
tracks most of the slow part, and the kernel's errors add noise. The kernel is a sensing tool,
not an NLI compensator. Right: the pilot ghost grows with launch power and crosses the real
20 mrad hum near 0 dBm. The stars are what is left after cancellation.

### F6: when do ghosts matter?

![map](assets/fig_map.png)

A semi-analytic map, built from the measured H(0) slope and the measured 5 % residual. It shows
how far the 1.3 kHz ghost rises above the laser phase-noise floor in a 1-s observation, against
launch power and combined laser linewidth. Without cancellation, the ghost is a 10 dB "false
alarm" up to tens of Hz of linewidth. With cancellation, the whole map moves down by about 26 dB, a factor of about 380 in linewidth.

### F7: event detection

![detect](assets/fig_detect.png)

The detector is a causal 300–3000 Hz band-pass followed by short-time energy (128-sample
windows), with an alarm at more than 6× the median. That is a simple CFAR rule with no tuning
per scenario. On the raw +3 dBm trace it fires at the add/drop (19–23 ms) and **misses** the
knock, because the ghost tones raise the median. On the cancelled trace it fires only at the
knock (35.2–39.2 ms), exactly as on the noise-free truth. At 0 dBm the raw detector finds the
knock but also raises the false alarm.

### F8: the MATLAB receiver on exported blocks

![matlab](assets/fig_matlab.png)

See the next section.

## The OptiSystem build and the MATLAB receiver

OptiSystem has no model for a vibrating cable, for pilot dithers on a WDM neighbour, or for
handing blocks to an offline sensing receiver. The co-simulation components in
`optisystem/matlab/` add these:

| file | role in OptiSystem |
|---|---|
| `isac_pilot_dither.m` | multiplies a channel's field by √(1 + m·sin 2πft), or switches it on at t<sub>on</sub>; one block per iteration |
| `isac_vibration.m` | multiplies the whole WDM field by exp(jφ<sub>vib</sub>) (hum + decaying knock), between two fibre loops |
| `isac_probe.m` | saves each iteration's sampled field (`Signal`, `Time`, `CentralFrequency`, index) to a `.mat` |
| `isac_state.m` | the shared block counter (one OptiSystem iteration = one sensing sample) |
| `isac_receiver.m` | offline sensing receiver: per-channel CD compensation, timing, blind phase, decisions, kernel fit, π/2 resolution, cancellation |
| `run_check.m` | runs the receiver on exported blocks and compares with the truth |

`optisystem/LAYOUT.md` gives the full layout (mermaid diagram), the global parameters (128 Gb/s,
8192 bits, 2 samples/bit, 1024 iterations) and the settings of every component.

### The MATLAB receiver on exported blocks

OptiSystem was **not** run for this repository (no licence in the build environment). To still
test the MATLAB side end to end, `e3_export_for_matlab.py` writes 384 blocks of the twin's
received WDM field in exactly the layout `isac_probe.m` produces. `run_check.m` then runs
`isac_receiver.m` on them in GNU Octave 8.4. The scenario: +3 dBm, two pilot dithers, a
neighbour added at 6 ms, a 420 Hz hum and 1 Hz lasers.

This receiver knows nothing the twin knows. It estimates timing, phase, decisions and channel
powers from the field alone. Two issues came up and were fixed:

* **π/2 slips at add/drop.** When a neighbour switches on, the phase jumps by 0.76 rad, which is
  more than π/4. A nearest-quadrant rule calls this a cycle slip. The receiver therefore
  resolves the π/2 ambiguity *after* the kernel fit, using the predicted slow XPM.
* **Decision bias.** At +3 dBm the effective SNR is about 12 dB and the fast XPM is about
  0.1 rad rms. Hard 16-QAM decisions follow the rotation, so the measured phase under-reads the
  XPM and the first fit gives about half the true gain. The receiver now refits with
  centre-channel decisions taken after removing the predicted fast XPM (`P.iter`, default 3).

| decision refits | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| kernel DC gains (data-aided fit: 1.0–1.12) | 0.31–0.54 | 0.54–0.85 | 0.64–0.98 | 0.70–0.99 |
| rms XPM error, raw → cancelled (mrad) | 307 → 221 | 307 → 155 | 306 → 127 | 306 → 110 |
| 1.3 kHz ghost, cancelled (raw 48, truth 3.4 mrad) | 30.0 | 17.4 | 11.8 | 9.8 |
| 2.15 kHz ghost, cancelled (raw 18.6, truth 6.2 mrad) | 9.1 | 4.2 | 2.3 | 2.0 |

With the transmitted symbols on the same blocks, a 64-block Python check gives gains of
1.0–1.12. The remaining gap is therefore the cost of blind pre-FEC decisions at 12 dB SNR. In
a real transponder the re-encoded post-FEC data is error-free and would close this gap, at the
cost of FEC latency. The twin's own traces (E2) use that data-aided route, which is why its
numbers are better. The block phase of the MATLAB receiver matches the twin's within 6.9 mrad
rms, so the front end is right. The difference is in the decisions only. The +100 GHz channel
(ch 4) is fitted worst because it is off for the first 6 ms, so fewer blocks inform its kernel.

## Run it

```bash
pip install -r requirements.txt
python3 -m pytest -q tests                 # 7 tests, < 1 s
cd experiments && bash run_all.sh          # ~1 h, everything cached in cache/
python3 ../figures/make_gif.py             # assets/demo.gif
```

Only the MATLAB check, on its own:

```bash
python3 experiments/e3_export_for_matlab.py 3 384
octave --no-gui --eval "addpath('optisystem/matlab'); run_check('cache/blocks_P+3')"
```

With OptiSystem, follow `optisystem/LAYOUT.md`, then `R = isac_receiver(<probe folder>)`.

## Repository layout

```
isacfiber/            the twin: link.py (SSFM WDM link), dsp.py (phases, SNR, XPM kernel),
                      sensing.py (laser, vibration, pilots, detector), simulate.py (cached runs)
experiments/          e1 power sweep · e2 ghost traces · e3 export for MATLAB · common.py scenario
optisystem/LAYOUT.md  OptiSystem layout and component settings
optisystem/matlab/    co-simulation components, isac_receiver.m, run_check.m
figures/              make_figures.py (F1–F8), make_gif.py
results/              JSON results, traces (npz), logs
assets/               figures, hero.svg, demo.gif
tests/                test_twin.py
```

## Limitations

Read these before quoting a number.

* **OptiSystem itself was not run.** The OptiSystem layout and the MATLAB components follow
  OptiSystem's co-simulation interface (`InputPort1.Sampled(k).Signal`, `Parameter0..`), but they
  were not executed inside OptiSystem. Only the receiver was run, in Octave, on twin blocks in
  the probe's format. The `.osd` project file is not included.
* **Single polarisation.** Real transponders are dual-polarisation, where XPM includes
  cross-polarisation terms and the polarisation state also senses vibration. With all the power
  in one polarisation the nonlinearity is stronger than in a dual-polarisation line, so the SNR
  optimum here is below −4 dBm. The values of H(0) scale differently with dual polarisation;
  the method does not change.
* **Block-sampled time.** Each sensing sample is an independent 2048-symbol (64 ns) simulation
  with that block's channel powers. A real transponder averages a continuous stream. Everything
  slower than a block is modelled correctly, but nothing inside a block carries over to the next.
* **1 Hz combined laser linewidth.** This matches the ultra-narrow lasers used in field trials of
  transponder phase sensing. Commercial transponder lasers are around 100 kHz, which would bury
  all of this under laser noise unless the laser phase is removed first, for example with a
  reference channel or a loop-back. F6 shows how the conclusions move with linewidth.
* **Small line.** The line has five channels and ten identical spans, with no PMD, no
  polarisation effects, no amplifier transients with realistic dynamics, and no ROADM filtering.
  Add/drop is an ideal step.
* **Known neighbour powers.** The canceller needs each neighbour's average power per block. The
  twin gives the true values. The MATLAB receiver estimates them from the received field (max
  error 1.7 %). A deployed system would read them from channel monitors or the neighbours'
  receivers.
* **Data-aided twin vs blind MATLAB receiver.** The twin's traces use the transmitted symbols
  (post-FEC data). The MATLAB receiver uses blind decisions and, after three refits, reaches gains of
  0.87–0.99 rad (0.70 for the late-added channel; data-aided: 1.0–1.12). Its ghost suppression is correspondingly weaker (see the table above).
* **Synthetic events.** The vibration is a 420 Hz hum plus a decaying 900 Hz knock (200 mrad).
  These are not field recordings. The detector is a simple energy rule, not a classifier.
* **No localisation.** The sensor reports *that* the cable moved, not *where*. Localisation needs
  a bidirectional or loop-back measurement, as in the prior work below.

## Prior work and what is new here

Vibration sensing from the phase that a coherent transponder recovers is established:

* the NEC patent US 11,982,552 B2, *Vibration detection using phase recovered from an optical
  transponder with coherent detection*;
* G. A. Wellbrock *et al.*, "Field trial of vibration detection and localization using coherent
  telecom transponders over 380-km link," OFC 2021, paper F3B.2;
* E. Ip *et al.*, "Vibration detection and localization using modified digital coherent telecom
  transponders," *J. Lightwave Technol.* 40(5), 1472–1482, 2022;
* M. Mazur *et al.*, "Transoceanic phase and polarization fiber sensing using real-time coherent
  transceiver," arXiv:2109.06820 (real-time phase and polarisation readout while transmitting).

Those works establish the sensing itself. What this repository adds, as far as I could find:

1. it names **XPM ghost vibrations** from neighbour power changes as a false-alarm mechanism for
   in-service phase sensing, and quantifies them: slow-XPM gain 2γ·L<sub>eff</sub>·N·P (also for
   the channel's own power), and a 4 % pilot dither already outweighs a 20 mrad real vibration
   at 0 dBm;
2. it introduces a **self-calibrating canceller** fitted on intra-block traffic fluctuations,
   blind to the vibration by construction, which suppresses pilot ghosts by 25–41 dB and the
   add/drop step by 26 dB in the twin;
3. it gives an **OptiSystem + MATLAB** route to reproduce the effect in a commercial simulator,
   with an end-to-end check of the MATLAB receiver.

If you know of earlier work on XPM-induced false alarms in transponder-based sensing, please open
an issue. I will cite it.

## Licence

MIT. See `LICENSE`.
