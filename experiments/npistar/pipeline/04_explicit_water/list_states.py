"""Write the (minima file, state) list for the per-state MD array job
(run in the miqa environment): one line per lowest (isomer, pucker) state of every
model compound, as simulated by npistar_solvated_md.

Usage: python list_states.py <minima dir> [<minima dir> ...] > states.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

from ase.io import read

from fairchem.core.scripts.npistar_solvated_md import lowest_states

for directory in sys.argv[1:]:
    for path in sorted(Path(directory).glob("*.extxyz")):
        for state in lowest_states(read(path, index=":")):
            print(path, f"{state.info['isomer']}_{state.info['pucker']}")
