import torch

from tests.unit.cartesian_fixture import CartesianTestCase, cartesian_config, cartesian_simulation
from wx_factory.jacobian import AutodiffJacobian


class AutodiffJacobianTestCase(CartesianTestCase):
    def test_matches_analytic_euler_linearization(self):
        config = cartesian_config(2)
        config.jacobian = "autodiff"
        sim = cartesian_simulation(config)
        rhs = sim.rhs.full
        state = sim.Q.clone()
        state[1:4] += 0.1 * self.random_like(state[1:4])
        direction = self.random_like(state)
        expected = 2.0 * rhs.linearize(state)(direction).flatten()
        torch.testing.assert_close(AutodiffJacobian(2.0, state, rhs)(direction), expected, rtol=1e-12, atol=1e-12)

    def test_matches_analytic_linearization_of_the_flux_form(self):
        config = cartesian_config(2)
        config.jacobian = "autodiff"
        config.vertical_rho_theta_form = "flux"
        sim = cartesian_simulation(config)
        rhs = sim.rhs.full
        state = sim.Q.clone()
        state[1:4] += 0.1 * self.random_like(state[1:4])
        direction = self.random_like(state)
        expected = rhs.linearize(state)(direction).flatten()
        torch.testing.assert_close(AutodiffJacobian(1.0, state, rhs)(direction), expected, rtol=1e-12, atol=1e-12)

    def test_flux_form_changes_only_the_rho_theta_tendency(self):
        tendencies = {}
        for form in ("product_rule", "flux"):
            config = cartesian_config(2)
            config.vertical_rho_theta_form = form
            sim = cartesian_simulation(config)
            state = sim.Q.clone()
            state[1:4] += 0.1 * torch.ones_like(state[1:4])
            tendencies[form] = sim.rhs.full(state)
        torch.testing.assert_close(tendencies["flux"][:4], tendencies["product_rule"][:4], rtol=0, atol=0)
        self.assertGreater((tendencies["flux"][4] - tendencies["product_rule"][4]).abs().max().item(), 0.0)

    def test_exact_for_small_perturbations_of_a_large_state(self):
        # Finite differences scale their step with the whole state; forward mode has no step.
        state = torch.tensor([1e5, 300.0, 1.0], dtype=torch.float64)
        direction = torch.tensor([1e-6, 2e-7, 3e-8], dtype=torch.float64)
        operator = AutodiffJacobian(1.0, state, lambda value: value**2)
        torch.testing.assert_close(operator(direction), 2 * state * direction, rtol=1e-15, atol=0)
