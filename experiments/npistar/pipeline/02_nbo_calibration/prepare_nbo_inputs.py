"""Rewrite the B3LYP/6-311++G(2d,p) NBO single points in source/ at the IQA training level.

Each job keeps its geometry, connectivity, charge/spin and NBO keylist, and becomes two steps:
1. M06-2X/jun-cc-pVDZ SCF with Output=WFX (for AIMAll),
2. NBO from the converged checkpoint (Geom=AllCheck Guess=Read).
Gaussian 16 segfaults in l9999 when Pop=NBORead and Output=WFX share one step, and SaveNBOs
overwrites the checkpoint MOs with NBOs, so the WFX has to be written first.

    python prepare_nbo_inputs.py $NPISTAR_WORK/literature/PMC3940535 data/nbo/m062x_inputs

Source: the Gaussian inputs of Bartlett et al. 2013, SI 2 and 3 (si_002: Asn NH i+2,
si_003: i+6 and non-local fragments), unpacked to si_00*/<name>.com.txt.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

SOURCE_LEVEL = "b3lyp/6-311++g(2d,p)"
TARGET_LEVEL = "M062X/Jun-cc-pVDZ"
LINK0 = "%nprocshared=6\n%mem=12GB"  # two jobs of 6 threads on 12 physical cores (run_dft.sh)
# 1w6s: duplicated methyl C (element "?s", 0.03 A apart); 3fzeA: CH2 radical cap (doublet);
# 3kma: Pop=NBORead without a $NBO keylist.
BROKEN = frozenset({"1w6s_356_386", "3fzeA_708_617", "3kma_75_102"})


def split_source(text: str) -> tuple[str, str, str]:
    """Return route, molecule section (title through connectivity) and NBO keylist."""
    lines = text.splitlines()
    if not (lines[0].startswith("%chk=") and lines[1].startswith("%nproc=")):
        raise ValueError(f"unexpected Link 0 section: {lines[:2]}")
    route_end = lines.index(
        "", 2
    )  # the route section may span several lines up to a blank one
    route = " ".join(line.strip() for line in lines[2:route_end])
    if not route.startswith("#") or SOURCE_LEVEL not in route.lower():
        raise ValueError(f"unexpected route: {route}")
    body = "\n".join(lines[route_end:])
    nbo = re.search(
        r"^\$nbo\b.*?\$end", body, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL
    )
    if nbo is None:
        raise ValueError("no $NBO keylist")
    if body[nbo.end() :].strip():
        raise ValueError(f"input after the $NBO keylist: {body[nbo.end() :]!r}")
    return route, body[: nbo.start()].strip("\n"), nbo.group(0)


def two_step_input(name: str, text: str) -> str:
    route, molecule, nbo = split_source(text)
    route = re.sub(
        re.escape(SOURCE_LEVEL), TARGET_LEVEL, route, count=1, flags=re.IGNORECASE
    )
    pop = re.search(r"\s+pop=\([^)]*\)", route, flags=re.IGNORECASE)
    geom = re.search(r"geom=connectivity", route, flags=re.IGNORECASE)
    if pop is None or geom is None:
        raise ValueError(f"route lacks pop=(...) or geom=connectivity: {route}")
    wfx_route = route[: pop.start()] + route[pop.end() :] + " Output=WFX"
    nbo_route = route[: geom.start()] + "geom=allcheck guess=read" + route[geom.end() :]
    nbo = re.sub(
        r"\bFILE=FORM\b", f"FILE={name}_form", nbo
    )  # the one keylist with a generic name
    link0 = f"{LINK0}\n%chk={name}.chk"
    return f"{link0}\n{wfx_route}\n\n{molecule}\n\n{name}.wfx\n\n--Link1--\n{link0}\n{nbo_route}\n\n{nbo}\n\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="directory with si_*/<name>.com.txt")
    parser.add_argument("out", type=Path, help="directory for <name>.gjf")
    args = parser.parse_args()
    sources = {
        path.name.removesuffix(".com.txt"): path
        for path in sorted(args.source.glob("*/*.com.txt"))
    }
    missing = BROKEN - sources.keys()
    if missing:
        raise FileNotFoundError(
            f"broken inputs not found in {args.source}: {sorted(missing)}"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in sources.items():
        if name not in BROKEN:
            (args.out / f"{name}.gjf").write_text(
                two_step_input(name, path.read_text())
            )
    print(
        f"wrote {len(sources) - len(BROKEN)} inputs to {args.out}, skipped {sorted(BROKEN)}"
    )


if __name__ == "__main__":
    main()
