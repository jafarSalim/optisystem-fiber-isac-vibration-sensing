# Building the link in OptiSystem

This folder turns OptiSystem into the sensing testbed. OptiSystem simulates the transmitters,
fibre, amplifiers and nonlinearity. Three MATLAB co-simulation components add what OptiSystem
has no model for:

* neighbour-channel pilot dithers and add/drop events;
* a vibration on the cable;
* a probe that hands every block to the offline sensing receiver.

> **Note.** An OptiSystem project file (`.osd`) is binary and tied to the OptiSystem version, so
> it is not in this repository: build the layout below in your own OptiSystem (tested design
> values, component names as in OptiSystem 21/22). Everything in `matlab/` runs as is. It has
> been run in GNU Octave 8.4 on blocks written in exactly the probe's format by the Python twin
> (see the main README, *MATLAB receiver check*).

## Layout

```mermaid
flowchart LR
  subgraph TX[5 x 16-QAM transmitters, 32 GBd, 50 GHz grid]
    T1[Tx ch0 193.00 THz] --> M
    T2[Tx ch1 193.05 THz] --> P1[isac_pilot_dither<br/>m=0.04, f=1300 Hz] --> M
    T3[Tx ch2 193.10 THz<br/>sensing channel] --> M
    T4[Tx ch3 193.15 THz] --> P3[isac_pilot_dither<br/>m=0.02, f=2150 Hz] --> M
    T5[Tx ch4 193.20 THz] --> P4[isac_pilot_dither<br/>m=0, t_on=0.020 s] --> M
  end
  M[Power combiner 5x1] --> L1[Loop x5:<br/>SMF 80 km + EDFA 16 dB, NF 5 dB]
  L1 --> V[isac_vibration<br/>hum 420 Hz 20 mrad<br/>knock 35 ms 200 mrad 900 Hz]
  V --> L2[Loop x5:<br/>SMF 80 km + EDFA 16 dB, NF 5 dB]
  L2 --> PR[isac_probe<br/>N = 1024] --> RX[coherent receivers + DSP<br/>optional, for BER]
```

## Global parameters

| Parameter | Value | Why |
|---|---|---|
| Bit rate | 128 Gb/s | 32 GBd × 4 bit (16-QAM) |
| Sequence length | 8192 bits | 2048 symbols per block, the same as the twin |
| Samples per bit | 2 | 256 GS/s = 8 samples per symbol, covers ±128 GHz (5 channels) |
| Iterations | 1024 | one iteration = one block = one sensing sample (20 kS/s → 51.2 ms trace) |

## Transmitters (×5)

For each channel use `PRBS Generator` → `QAM Sequence Generator` (16-QAM) → two
`M-ary Pulse Generator`s (I and Q) → root-raised-cosine filters (roll-off 0.1) →
`Optical IQ Modulator` driven by a `CW Laser`.

* Laser frequencies: 193.00 / 193.05 / 193.10 / 193.15 / 193.20 THz.
* Linewidth 0, because laser phase noise is added offline (it is block-constant).
* Power per channel: the launch power under study, e.g. 0 or 3 dBm.

## Fibre and amplifiers

| Component | Setting |
|---|---|
| `Optical Fiber` | 80 km, attenuation 0.2 dB/km, dispersion 17 ps/nm/km, slope 0, effective area 80 µm², n2 = 2.6e-20 m²/W (γ ≈ 1.3 /W/km), PMD off, single polarisation |
| `Optical Amplifier` (EDFA) | gain 16 dB (= span loss), noise figure 5 dB |
| `Loop Control` | 5 loops, then `isac_vibration`, then 5 more loops (a loop cannot hold a component in its middle) |

## The MATLAB components

In every `MATLAB Component`:

* set *Load from file* to the `.m` file;
* set *Sampled signal domain* = Time;
* use one optical input port and one optical output port;
* add `optisystem/matlab` to the MATLAB path.

| File | Where | Parameters |
|---|---|---|
| `isac_pilot_dither.m` | on the branch of channel 1, 3 and 4, before the combiner | `Parameter0` depth m, `Parameter1` dither Hz, `Parameter2` sensing rate (20e3), `Parameter3` switch-on time (s, −1 = always on) |
| `isac_vibration.m` | between loop 1 and loop 2 | `Parameter0..6`: hum amp, hum Hz, knock time, knock amp, knock Hz, knock decay, sensing rate |
| `isac_probe.m` | after loop 2 | `Parameter0` = number of blocks (1024) |

`isac_state.m` holds the shared block counter. Run `isac_state('reset')` in MATLAB before you
start a simulation.

## After the run

```matlab
addpath('optisystem/matlab')
R = isac_receiver(fullfile(tempdir, 'isac_blocks'));   % sensing trace, kernel, cancellation
plot(R.t, R.theta - mean(R.theta), R.t, R.clean - mean(R.clean))
disp([R.tones; 1e3*R.tone_raw; 1e3*R.tone_clean])      % Hz, ghost/true tone in mrad before/after
```

`R.tone_raw` / `R.tone_clean` are fitted over the whole trace. If a neighbour is switched on
during the run, the step leaks into every frequency: fit only after it, as `run_check.m` does
(`R.t > 8e-3` for a switch-on at 6 ms).

For a fair comparison with the twin's numbers in the main README, use the same scenario
(`experiments/e2_ghosts.py`) and add 1 Hz laser phase noise to `R.theta` offline, or compare the
tone amplitudes, which laser noise barely touches.
