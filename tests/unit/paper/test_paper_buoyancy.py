"""Guard the results of the buoyancy reversal paper, reproduced by scripts/paper_buoyancy, against accidental changes.

The configurations and fingerprints in paper_buoyancy_reference.json come from the commit that produced the paper.
A change that makes these tests fail changes the results of the paper: the reference must then be updated only
deliberately, after rerunning scripts/paper_buoyancy/verify_data.py.
"""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

import numpy
import torch

PAPER = Path(__file__).resolve().parents[3] / "scripts" / "paper_buoyancy"
REFERENCE = Path(__file__).with_name("paper_buoyancy_reference.json")
sys.path.insert(0, str(PAPER))

import column_inversion
import common
import verify_data

FORMS = ("flux", "conservative", "direct")

# The options of the experiments of the paper, on grids small enough for a unit test.
EXPERIMENTS = {
    "gravity_wave": {
        "Grid": {"x1": 300000, "z1": 10000},
        "Test_case": {"case_number": 7, "gravity_wave_amplitude": 0.01},
        "Time_integration": {"dt": 10, "t_end": 10, "tolerance": 1e-12},
        "Spatial_discretization": {"num_solpts": 4, "num_elements_horizontal": 6, "num_elements_vertical": 2},
    },
    "linear_gravity_wave": {
        "Grid": {"x1": 300000, "z1": 10000},
        "Test_case": {"case_number": 71, "gravity_wave_amplitude": 0},
        "Time_integration": {"dt": 1, "t_end": 1},
        "Spatial_discretization": {"num_solpts": 3, "num_elements_horizontal": 6, "num_elements_vertical": 2},
    },
    "bubble": {
        "Grid": {"lateral_boundary": "wall", "x1": 1000, "z1": 1500},
        "Test_case": {"case_number": 2, "bubble_theta": 303.15},
        "Time_integration": {"dt": 1, "t_end": 1, "tolerance": 1e-12},
        "Spatial_discretization": {"num_solpts": 4, "num_elements_horizontal": 4, "num_elements_vertical": 3},
    },
}


def experiment_options(experiment: str, form: str) -> dict[str, dict]:
    options = {name: dict(values) for name, values in EXPERIMENTS[experiment].items()}
    options["Device"] = {"pytorch_device": "cpu"}
    options["Spatial_discretization"]["jacobian"] = "autodiff" if form == "direct" else "analytic"
    return options


def resolved_options(experiment: str, form: str) -> dict:
    """Every option that the model reads, except those that only control the output."""
    config = common.paper_configuration(form, experiment_options(experiment, form))
    values = {
        f"{section}.{name}": getattr(config, name)
        for section, names in config.sections.items()
        if section != "Output_options"
        for name in names
    }
    return json.loads(json.dumps(values, default=str))


def fingerprints(experiment: str, form: str) -> list[list[float]]:
    """Weighted sums, per variable, of the tendency and of a Jacobian action at a perturbed state."""
    # Earlier simulations of the same process leave inference mode on, which breaks forward-mode derivatives.
    with torch.inference_mode(form != "direct"):
        with contextlib.redirect_stdout(io.StringIO()):
            simulation = common.paper_simulation(form, experiment_options(experiment, form))
        rhs = simulation.rhs.full
        generator = torch.Generator().manual_seed(1)
        state = simulation.Q.clone()
        state = state * (1 + 0.01 * torch.randn(state.shape, generator=generator, dtype=state.dtype))
        state[1:4] += torch.randn(state[1:4].shape, generator=generator, dtype=state.dtype)
        direction = torch.randn(state.shape, generator=generator, dtype=state.dtype)
        direction[[0, 4]] *= 0.01
        if form == "direct":
            action = torch.func.jvp(rhs, (state,), (direction,))[1]
        else:
            action = rhs.linearize(state)(direction).reshape(state.shape)
        sums = []
        for seed, value in zip((2, 3), (rhs(state), action)):
            weights = torch.rand(value.shape, generator=torch.Generator().manual_seed(seed), dtype=value.dtype)
            weighted = value * weights
            sums.append([[float(weighted[v].sum()), float(weighted[v].abs().sum())] for v in range(value.shape[0])])
        return sums


def record() -> dict:
    return {
        "options": {e: {f: resolved_options(e, f) for f in FORMS} for e in EXPERIMENTS},
        "fingerprints": {e: {f: fingerprints(e, f) for f in FORMS} for e in EXPERIMENTS},
    }


class PaperBuoyancyTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = json.loads(REFERENCE.read_text())

    def test_paper_options_are_unchanged(self):
        # A changed default, or an option value whose meaning changes, would change the paper silently.
        for experiment in EXPERIMENTS:
            for form in FORMS:
                with self.subTest(experiment=experiment, form=form):
                    options = resolved_options(experiment, form)
                    for name, expected in self.reference["options"][experiment][form].items():
                        self.assertTrue(name in options, f"option {name} of the paper no longer exists")
                        self.assertEqual(options[name], expected, f"option {name} of the paper changed")

    def test_paper_operators_are_unchanged(self):
        # Catches any change of the discretization of the three forms, whatever its cause.
        for experiment in EXPERIMENTS:
            for form in FORMS:
                with self.subTest(experiment=experiment, form=form):
                    sums = fingerprints(experiment, form)
                    expected = self.reference["fingerprints"][experiment][form]
                    for output, (values, references) in enumerate(zip(sums, expected)):
                        for variable, ((total, _), (reference, scale)) in enumerate(zip(values, references)):
                            self.assertLessEqual(
                                abs(total - reference), 1e-12 * scale, f"output {output}, variable {variable}"
                            )

    def test_column_growth_rates_match_the_paper(self):
        # Fig. 3, end to end, with the tolerances of verify_data.py.
        with contextlib.redirect_stdout(io.StringIO()), torch.inference_mode(False):
            table = column_inversion.inversion_table()
        reference = numpy.genfromtxt(common.REFERENCE / "column_inversion.dat", names=True)
        for column, values in table.items():
            relative, absolute = verify_data.TOLERANCES[("column_inversion.dat", column)]
            numpy.testing.assert_allclose(values, reference[column], rtol=relative, atol=absolute, err_msg=column)


if __name__ == "__main__":
    if "--record" in sys.argv:
        REFERENCE.write_text(json.dumps(record(), indent=1) + "\n")
    else:
        unittest.main()
