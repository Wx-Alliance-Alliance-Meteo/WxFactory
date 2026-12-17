#!/usr/bin/env python3
"""Rising thermal bubble with the three vertical rho*theta forms (Figs. 7 and 8, Sect. 6.3).

Writes results/bubble_conservation.dat, the data of Fig. 7, and results/bubble_snapshots.npz, which
plot_bubble_snapshots.py reads. The integration with the direct product-rule form is expected to fail.
The three integrations take several hours on a laptop GPU, most of it for the direct form, whose Jacobian
is applied by automatic differentiation.

Each form saves its progress in results/bubble_<form>.checkpoint after every time step. An interrupted run
continues from there when the script is started again, and a finished form is not repeated. Delete these
files to start over, in particular after a change of the settings or of the model.
"""

import argparse
import os
import time

import numpy
import torch
from common import RESULTS, paper_simulation, quiet_step, scalar_integrals, vertical_plane, write_table

BACKGROUND_THETA = 303.15
TIME_STEP, END_TIME = 5, 1080
SNAPSHOT_TIMES = (700, 1080)
# Column names of the data file, with the form each one refers to.
COLUMNS = {"naive": "direct", "flux": "flux", "conservative": "conservative"}


def checkpoint_path(form: str):
    return RESULTS / f"bubble_{form}.checkpoint"


def load_checkpoint(form: str) -> dict | None:
    """Return the saved progress of one form, or None if it has not started."""
    path = checkpoint_path(form)
    # The file holds NumPy arrays and is written by this script only.
    return torch.load(path, weights_only=False) if path.exists() else None


def save_checkpoint(form: str, progress: dict) -> None:
    """Replace the checkpoint in one operation, so that an interruption cannot leave a partial file."""
    path = checkpoint_path(form)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as file:
        torch.save(progress, file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def run(form: str) -> None:
    """Integrate one form to the end or to its failure, from its last checkpoint if there is one."""
    progress = load_checkpoint(form)
    if progress is not None and progress["finished"]:
        print(f"{form}: already finished", flush=True)
        return

    simulation = paper_simulation(
        form,
        {
            "Grid": {"lateral_boundary": "wall", "x1": 1000, "z1": 1500},
            "Test_case": {"case_number": 2, "bubble_theta": BACKGROUND_THETA},
            "Time_integration": {"dt": TIME_STEP, "t_end": END_TIME, "tolerance": 1e-12},
            "Spatial_discretization": {
                "jacobian": "autodiff" if form == "direct" else "analytic",
                "num_solpts": 5,
                "num_elements_horizontal": 19,
                "num_elements_vertical": 30,
            },
        },
    )
    # The solver starts each step from the substep and Krylov dimension of the previous one.
    startup = simulation.integrator.solve_exponential.keywords["startup"]

    def perturbation():
        return simulation.Q[4] / simulation.Q[0] - BACKGROUND_THETA

    initial = scalar_integrals(simulation)
    if progress is None:
        drift, extremum = numpy.full((2, END_TIME // TIME_STEP + 1), numpy.nan)
        extremum[0] = float(abs(perturbation()).max())
        progress = {
            "finished": False,
            "step": 0,
            "drift": drift,
            "extremum": extremum,
            "density_drift": 0.0,
            "snapshots": {
                "x": vertical_plane(simulation.geometry.X1)[0],
                "z": vertical_plane(simulation.geometry.X3)[:, 0],
            },
            "seconds": 0.0,
        }
    else:
        simulation.Q = progress["state"].to(simulation.Q.device)
        simulation.step_id = progress["step"]
        simulation.t = progress["step"] * simulation.config.dt
        vars(startup).update(progress["startup"])
        print(f"{form}: continuing from {progress['step'] * TIME_STEP} s", flush=True)

    drift, extremum = progress["drift"], progress["extremum"]
    for step in range(progress["step"] + 1, extremum.size):
        start = time.perf_counter()
        try:
            quiet_step(simulation)
        except (ArithmeticError, RuntimeError, ValueError) as error:
            # Running out of memory says nothing about the numerical scheme.
            if isinstance(error, torch.OutOfMemoryError):
                raise
            print(f"{form}: step {step} raised {type(error).__name__}: {error}")
            break
        largest = float(abs(perturbation()).max())
        if not numpy.isfinite(largest):
            break
        changes = abs(scalar_integrals(simulation) / initial - 1)
        # An exactly zero change cannot appear on the logarithmic axis of the figure.
        drift[step] = changes[1] or numpy.nan
        extremum[step] = largest
        if step * TIME_STEP in SNAPSHOT_TIMES:
            progress["snapshots"][f"{form}_{step * TIME_STEP}"] = vertical_plane(perturbation())
        progress |= {
            "step": step,
            "state": simulation.Q.cpu(),
            "startup": dict(vars(startup)),
            "density_drift": max(progress["density_drift"], changes[0]),
            "seconds": progress["seconds"] + time.perf_counter() - start,
        }
        save_checkpoint(form, progress)
        if step * TIME_STEP % 60 == 0:
            minutes = progress["seconds"] / 60
            print(f"{form}: {step * TIME_STEP} s, max|theta'| = {largest:.3f} K, {minutes:.1f} min", flush=True)

    progress["finished"] = True
    save_checkpoint(form, progress)
    last = progress["step"]
    print(f"{form}: {'completed' if last == extremum.size - 1 else 'failed after'} {last * TIME_STEP} s")
    print(f"  largest relative change of the integral of rho: {progress['density_drift']:.1e}")
    print(f"  largest relative change of the integral of rho*theta: {numpy.nanmax(drift):.1e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # The direct form is the slowest and does not contribute to Fig. 8.
    order = ("flux", "conservative", "direct")
    parser.add_argument("forms", nargs="*", metavar="form", help=f"forms to integrate (default: {' '.join(order)})")
    forms = parser.parse_args().forms or order
    if unknown := set(forms) - set(order):
        parser.error(f"unknown form: {', '.join(sorted(unknown))}")
    for form in forms:
        run(form)

    results = {form: load_checkpoint(form) for form in order}
    unfinished = [form for form, progress in results.items() if progress is None or not progress["finished"]]
    if not {"flux", "conservative"} & set(unfinished):
        path = RESULTS / "bubble_snapshots.npz"
        numpy.savez(path, **(results["flux"]["snapshots"] | results["conservative"]["snapshots"]))
        print(f"Wrote {path}")
    if unfinished:
        print(f"bubble_conservation.dat still needs: {', '.join(unfinished)}")
        return
    columns = {"t": numpy.arange(0, END_TIME + 1, TIME_STEP)}
    for name, form in COLUMNS.items():
        columns[f"{name}_drift"], columns[f"{name}_theta"] = results[form]["drift"], results[form]["extremum"]
    write_table(RESULTS / "bubble_conservation.dat", columns, ["%d"] + ["%.3e"] * 6)


if __name__ == "__main__":
    main()
