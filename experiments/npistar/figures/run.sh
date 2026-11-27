#!/bin/bash
# Figures, Source Data and Tables 1-2 from results/ alone (no $NPISTAR_WORK needed).
set -euo pipefail
: "${NPISTAR_PY_PREP:?set NPISTAR_PY_PREP (pipeline/env.sh.example)}"
F=$(cd "$(dirname "$0")" && pwd)
for script in figure_main figure_si_thioamides figure_si_partial figure_si_series figure_si_nulls figure_si_collagen; do
  "$NPISTAR_PY_PREP" -I -W ignore "$F/$script.py"
done
"$NPISTAR_PY_PREP" -I -W ignore "$F/../pipeline/01_validation/table1_validation.py"
