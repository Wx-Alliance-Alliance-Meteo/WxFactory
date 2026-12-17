# Buoyancy reversal in flux-form DG models

Scripts that reproduce the numerical experiments and data-based figures of the paper

> Gaudreault, S., Wei, S., Panday, S., Dallerit, V., and Birken, P. *Buoyancy reversal from flux-form
> transport of potential temperature in discontinuous Galerkin models: mechanism and conservative remedy.*

Figures 1 and 2 are diagrams drawn in the LaTeX source of the paper, and need no data.

## Requirements

Install WxFactory and its dependencies as described in the [main README](../../README.md). All experiments
need a CUDA GPU, except `column_inversion.py` and `column_run.py` without `--channel`, which run on the CPU.
On a GPU with little memory, first set

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## Running the experiments

Run the scripts from this directory. They write their results to `results/`, which git ignores.

| Command | Reproduces | Approximate time |
|---|---|---|
| `./column_inversion.py --steady` | Fig. 3, Appendix C | 10 s |
| `./column_run.py` | Fig. 4, Sect. 6.1 | 10 min |
| `./column_run.py --channel` | channel with a background wind, Sect. 6.1 | 13 min |
| `./linear_gravity_wave_convergence.py` | Fig. 5, Table 1 | 4 min |
| `./skamarock_klemp.py`, then `./plot_skamarock_klemp.py` | Fig. 6, Sect. 6.2 | 50 min |
| `./bubble_run.py`, then `./plot_bubble_snapshots.py` | Figs. 7 and 8, Sect. 6.3 | 4 h |

The times were measured on a laptop with an NVIDIA RTX 4060 GPU. The scripts also print the values quoted in
the text.

The paper draws Figs. 3, 4, 5 and 7 in LaTeX from the files `results/*.dat`. The plotting scripts draw Figs. 6
and 8 as `results/skamarock_klemp.pdf` and `results/bubble_snapshots.pdf`.

### Rising thermal bubble

`bubble_run.py` integrates the flux, conservative and direct product-rule forms in turn. The direct form takes
about 3 h, because its Jacobian is applied by automatic differentiation. Its integration is expected to fail
after 685 s: this is the result shown in Fig. 7.

Progress is saved after every time step. If the script is interrupted, start it again and it continues from
the last step. To run only some of the forms, name them, as in `./bubble_run.py flux conservative`. To start
over, delete `results/bubble_*.checkpoint`.

## Checking the results

`reference/` contains the data and figures of the paper. To compare the regenerated data with them, run

```bash
./verify_data.py
```

Small differences are expected on other hardware or with other library versions. They matter most for the
smallest errors in Fig. 5 (`P = 5`, near 1e-11), which approach the tolerance of the Krylov solver, and for the
late stage of the bubble, where the flow is sensitive to round-off. The tolerances are listed in
`verify_data.py`.

## The three forms of the vertical transport of rho*theta

| Form in the paper | Name in the scripts | Implementation |
|---|---|---|
| flux form | `flux` | WxFactory option `vertical_rho_theta_form = flux` |
| conservative product-rule form | `conservative` | WxFactory option `vertical_rho_theta_form = product_rule` |
| direct product-rule form | `direct` | `DirectProductRuleRhs` in `common.py` |

The direct form does not conserve `rho*theta`. It serves only as a comparison in the paper, and is therefore
not an option of the model. In `bubble_conservation.dat`, its columns are named `naive`.

`common.py` also lists the model options shared by all experiments.
