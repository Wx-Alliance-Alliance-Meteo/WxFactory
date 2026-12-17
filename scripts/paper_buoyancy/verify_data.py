#!/usr/bin/env python3
"""Compare the regenerated data in results/ with the data of the paper in reference/."""

import sys

import numpy
from common import REFERENCE, RESULTS

# (file, column): (relative tolerance, absolute tolerance). The absolute tolerance covers values that are
# round-off noise or come from the small imbalance of the hydrostatic profile.
TOLERANCES = {
    ("column_inversion.dat", "N2"): (0, 0),
    ("column_inversion.dat", "flux"): (1e-6, 1e-14),
    ("column_inversion.dat", "conservative"): (1e-6, 1e-12),
    ("column_run.dat", "hours"): (0, 0),
    ("column_run.dat", "flux"): (5e-3, 0),
    ("column_run.dat", "conservative"): (5e-3, 1e-10),
    ("convergence_linear.dat", "dx"): (0, 0),
    **{("convergence_linear.dat", f"{name}{degree}"): (1e-5, 1e-12) for name in ("w", "th") for degree in (2, 3, 4, 5)},
    ("bubble_conservation.dat", "t"): (0, 0),
    **{("bubble_conservation.dat", f"{form}_theta"): (1e-2, 0) for form in ("naive", "flux", "conservative")},
    **{("bubble_conservation.dat", f"{form}_drift"): (1e-2, 1e-14) for form in ("naive", "flux", "conservative")},
}


def main() -> int:
    failures = 0
    for (name, column), (relative, absolute) in TOLERANCES.items():
        if not (RESULTS / name).exists():
            print(f"missing  {name} {column}")
            failures += 1
            continue
        result, reference = (numpy.genfromtxt(folder / name, names=True)[column] for folder in (RESULTS, REFERENCE))
        if column.endswith("_drift"):
            # An exactly zero change is written as nan, and round-off decides where this happens.
            result, reference = numpy.nan_to_num(result), numpy.nan_to_num(reference)
        matches = result.shape == reference.shape and numpy.allclose(
            result, reference, rtol=relative, atol=absolute, equal_nan=True
        )
        failures += not matches
        detail = f"largest difference {numpy.nanmax(abs(result - reference)):.1e}" if matches else "DIFFERS"
        print(f"{'ok' if matches else 'FAILED':8s} {name} {column}: {detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
