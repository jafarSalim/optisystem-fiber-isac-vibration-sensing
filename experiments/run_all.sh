#!/bin/bash
# Runs every experiment in order. Total ~1 h on a 2-core laptop; results are cached in cache/.
set -e
cd "$(dirname "$0")"
python3 e1_power_sweep.py
python3 e2_ghosts.py 0 3
python3 e3_export_for_matlab.py 3 384
# optional: the MATLAB/Octave receiver on the exported blocks (writes results/matlab_check.json)
if command -v octave >/dev/null; then
  (cd .. && octave --no-gui --eval "addpath('optisystem/matlab'); run_check('cache/blocks_P+3')")
fi
python3 ../figures/make_figures.py
