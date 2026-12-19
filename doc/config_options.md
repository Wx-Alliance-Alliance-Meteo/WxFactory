# WxFactory configuration options

Unknown options and options in the wrong section produce a warning, with a spelling suggestion when available. They remain ignored. Recognized options with inactive dependencies do not produce a warning.

| | | | | |
| - | - | - | - | - |
| | | | | |
 | **[Device]**          | **Type**  | **Default**  | **Valid range**           | **Description**  |
   | pytorch_device        | lc-str  | cuda    | {cuda, cpu}                      | Where the computation puts its tensors. Falls back to the CPU if no GPU is available  |
   | precision             | lc-str  | double  | {double, mixed}                  | Runtime floating-point mode. Mixed precision stores the model state and most runtime arrays in single precision, constructs static spatial coefficients in double precision before casting, and selectively uses double precision for accuracy-sensitive solver operations.  |
| | | | | |
 | **[Test_case]**       | **Type**  | **Default**  | **Valid range**           | **Description**  |
   | equations             | lc-str  | [none]  | {euler, shallow_water}           |   |
   | time_start            | lc-str  |         |                                  |   |
   | time_end              | lc-str  |         |                                  |   |
   | case_number           | int   | -1        |                                  |   |
   | gresho_mach          | float | 0.1 | positive | Maximum Mach number for Gresho case 651 only; adjusts background pressure, leaving the velocity profile unchanged. |
   | gravity_wave_amplitude  | float  | 0.01   |                                  | Amplitude (K) of the initial perturbation of the inertia-gravity wave tests: potential temperature for case 7 (Skamarock and Klemp, 1994), temperature for case 71 (Baldauf and Brdar, 2013).  |
   | bubble_rad            | float  | 0.0      |                                  |   |
   | advection_only        | str_to_bool  | False  |                              | Whether the Euler dynamics are frozen and only passive advection is integrated. Cartesian grids are always fully dynamical.  |
   | depth_approx          | lc-str  | deep    | {deep, shallow}                  |   |
   | topography_file       | cs-str  | [none]  |                                  |   |
   | initial_conditions    | cs-str  | [none]  |                                  | File that contains initial conditions for the simulation. Can be in Zarr (ERA5) or FST format  |
   | matsuno_wave_type     | lc-str  | [none]  |                                  |   |
   | matsuno_amp           | float  | [none]   |                                  |   |
   | bubble_theta          | float  | 0.0      |                                  |   |
| | | | | |
 | **[Time_integration]**  | **Type**  | **Default**  | **Valid range**         | **Description**  |
   | dt                    | float  | [none]   | [0.0, inf]                       |   |
   | t_end                 | float  | [none]   |                                  |   |
   | time_integrator       | lc-str  | [none]  |                                  |   |
   | tolerance             | float  | 1e-07    |                                  | Convergence tolerance of the implicit / exponential integrators' inner solver. Ignored by the explicit integrators (e.g. tvdrk3), which have no inner solve.  |
   | starting_step         | int   | 0         |                                  |   |
   | exponential_solver    | lc-str  | pmex    |                                  | Registered exponential-system solver. Built-ins are pmex, pmex_ne, kiops, and exode.  |
   | exode_method          | lc-str  | bs3(2)  | {bs3(2), dp5(4), m4(3), kc3(2), exlrk3(2), exlrk4(3), f14(12), dp8(7), f10(8), ark3(2)4l[2]sa, ark4(3)6l[2]sa, ark4(3)7l[2]sa, ark5(4)8l[2]sa, ark5(4)8l[2]sab, heun-euler-erk, ssp(2,2)-erk, ssp(4,2)-erk, ssp(10,2)-erk, erk-3-3, ssp(4,3)-erk, ssp(9,3)-erk, ssp(16,3)-erk, ssp(10,4)-erk, zonneveld-4-3-erk, ark4(3)6l[2]sa-erk, sayfy-aburub-4-3-erk, ark4(3)7l[2]sa-erk, fehlberg-erk, cash-karp-erk, ark5(4)8l[2]sa-erk, ark5(4)8l[2]sab-erk, verner-6-5-erk, fehlberg-8-7-erk}  | EXODE Runge-Kutta pair. The ARK pairs treat the vertical column Jacobian implicitly with the direct column solver and the rest explicitly (EPI with the analytic Euler Jacobian).  |
   | exode_controller      | lc-str  |         |                                  |   |
   | krylov_size           | int   | 1         | [0, inf]                         |   |
   | krylov_mmax           | int   | 64        | [1, inf]                         | Largest Krylov subspace the exponential solver may build. The solver stores mmax+1 basis vectors of the full state, so this caps its memory; lowering it trades memory for more internal substeps.  |
   | verbose_solver        | int   | 0         |                                  |   |
   | gmres_restart         | int   | 20        | [1, inf]                         |   |
   | column_batch_size | int | 2048 | [1, inf] | Maximum vertical columns per batch when assembling Euler direct column solves on GPU. Larger batches reduce repeated assembly overhead and use more memory. CPU uses all columns. |
   | splitting_integrator_1  | lc-str  | epi2  |                                  | One-step integrator for the explicit RHS partition F2 in Lie, Strang and OS22 splitting.  |
   | splitting_integrator_2  | lc-str  | ros2  |                                  | One-step integrator for the implicit RHS partition F1 in Lie, Strang and OS22 splitting.  |
   | os22_parameter        | float  | 0.5      | [0.0, 0.5]                       | Stage parameter p for the OS22 splitting coefficients [[(2p-1)/(2p-2), 1-p], [-1/(2p-2), p]]. The supported range 0 <= p <= 0.5 gives nonnegative substeps.  |
| | | | | |
 | **[Spatial_discretization]**  | **Type**  | **Default**  | **Valid range**   | **Description**  |
   | num_elements_vertical  | int  | 1         | [1, inf]                         |   |
   | expfilter_apply       | str_to_bool  | False  |                              | Apply an exponential modal filter to metric-weighted conservative quantities after each time step; Euler velocities are converted to conservative momentum for filtering.  |
   | num_solpts            | int   | [none]    | [1, inf]                         |   |
   | num_elements_horizontal  | int  | [none]  | [1, inf]                         |   |
   | riemann_mach_cutoff | float | 0.3 | (0, 1] | Mach floor in the velocity-jump pressure dissipation factor M0*(2-M0). The pressure-jump velocity correction is unscaled. |
   | vertical_transport_form  | lc-str  | product_rule  | {product_rule, flux}    | Vertical transport of rho*theta and of the tracer densities rho*q: the conservative product-rule form, or the flux form, which differentiates the rho*q flux and misplaces buoyancy at the grid scale (kept for comparison). Applies also to the prescribed-wind advection of cases 11 to 13. The partitioned Jacobian supports only product_rule.  |
   | reference_state       | lc-str  | none    | {none, lapse_rate}               | Hydrostatic reference state subtracted from the pressure gradient and gravity: none, or a resting state with temperature reference_temperature - reference_lapse_rate * Phi_e / g, a function of the effective potential. Face states are extrapolated relative to the reference, so a state equal to it has no tendency.  |
   | reference_temperature  | float  | 288.15  | [0.0, inf]                       | Temperature of the hydrostatic reference where Phi_e = 0 (K). The default is the standard atmosphere.  |
   | reference_lapse_rate  | float  | 0.0065   | [0.0, inf]                       | Temperature lapse rate of the hydrostatic reference (K/m): 0 is isothermal, g/cpd a constant potential temperature. The default is the standard-atmosphere troposphere. The reference temperature must stay positive below the model top.  |
   | face_reconstruction   | lc-str  | local_hydrostatic | {local_hydrostatic, reference} | Profile that rho and rho*theta are extrapolated against to the element faces: local_hydrostatic fits and freezes an element-local hydrostatic lapse-rate profile at the start of each time step. For a resting lapse-rate atmosphere whose fit passes the guard, the reconstructed face pressure jump is at roundoff. As a conservative guard, an element whose fitted temperature would fall below half its mean at a node or face uses an isothermal profile instead. The fit is computed in float64 with deviation storage, in the working precision otherwise. A fit that is not finite and positive, which requires an invalid density or rho*theta, stops the run, on GPU at the start of the next step. The volume pressure gradient and buoyancy are unchanged. reference, the behaviour of earlier versions, uses the hydrostatic reference instead (plain logarithms without one).  |
   | prognostic_state      | lc-str  | full    | {full, deviation}                | Stored density and rho*theta: the full values, or their deviations from the hydrostatic reference. Deviations keep in float32 the perturbations that rounding the full values would lose. Output and restart files hold the full state.  |
   | jacobian              | lc-str  | analytic  | {finite_difference, analytic, autodiff}  | Jacobian action for exponential and implicit solvers: double finite differences, analytic linearization, or forward-mode automatic differentiation of the right-hand side (exact for any form, but slower). Euler column solves use analytic vertical blocks in every mode.  |
   | expfilter_order       | int   | [none]    | [2, inf]                         | Positive even order of the exponential modal filter.  |
   | expfilter_cutoff      | float  | [none]   | [0.0, 1.0]                       | Normalized modal cutoff below which modes are left unchanged.  |
   | expfilter_strength    | float  | [none]   | [0.0, inf]                       | Strength alpha in the exponential modal-filter attenuation.  |
| | | | | |
 | **[Grid]**            | **Type**  | **Default**  | **Valid range**           | **Description**  |
   | grid_file             | lc-str  |         |                                  |   |
   | lateral_boundary      | lc-str  | donor_cell  | {donor_cell, wall, periodic}  | Lateral (horizontal) boundary treatment. donor_cell exchanges traces with the neighbouring tile (the cubed sphere's inter-panel donor cell); wall reflects the tile's own boundary trace (solid wall); periodic wraps the tile to its opposite edge. The cubed sphere always uses donor_cell; wall/periodic are for cartesian grids.  |
   | vertical_boundary     | lc-str  | wall        | {wall, periodic}             | Vertical boundary treatment for the Euler equations: wall reflects the boundary trace; periodic connects the top and bottom boundaries.  |
   | discretization        | lc-str  | dg      | {dg}                             | Direct flux reconstruction / discontinuous Galerkin spatial discretization. No finite-volume RHS is currently available.  |
   | grid_type             | lc-str  | [none]  | {cubed_sphere, cartesian3d}      |   |
   | lambda0               | angle24  | [none]  |                                 | Longitude in radians of the central point of panel 0  |
   | phi0                  | angle24  | [none]  |                                 | Latitude in radians of the central point of panel 0  |
   | alpha0                | angle24  | [none]  |                                 | Rotation in radians of the central meridian of panel 0  |
   | ztop                  | float  | 0.0      |                                  |   |
   | vertical_coord        | lc-str  | gal_chen  | {gal_chen, sleve}              | Terrain-following vertical coordinate. gal_chen decays the terrain linearly with height; sleve (Schar et al. 2002) decays the large- and small-scale parts of the terrain at different rates, so that small-scale features vanish faster aloft  |
   | vertical_stretch | float | 0.0 | [0, 20] | Dimensionless exponential vertical stretch: S(eta) = expm1(s eta)/expm1(s). Zero retains uniform spacing; positive values concentrate points near the surface. |
   | sleve_scale_large     | float  | 10000.0  |                                  | SLEVE decay scale height s1 of the large-scale topography (m)  |
   | sleve_scale_small     | float  | 2500.0   |                                  | SLEVE decay scale height s2 of the small-scale topography (m). Should be well below sleve_scale_large  |
   | x0                    | float  | [none]   |                                  |   |
   | x1                    | float  | [none]   |                                  |   |
   | y0                    | float  | 0.0      |                                  |   |
   | y1                    | float  | 1000.0   |                                  |   |
   | z0                    | float  | [none]   |                                  |   |
   | z1                    | float  | [none]   |                                  |   |
| | | | | |
 | **[Preconditioning]**  | **Type**  | **Default**  | **Valid range**          | **Description**  |
   | preconditioner        | lc-str  | none    | {none, element_block_jacobi}     | Preconditioner of the implicit integrators' linear solves. element_block_jacobi inverts the exact element-diagonal Jacobian blocks (shallow water).  |
   | verbose_precond       | int   | 0         |                                  |   |
| | | | | |
 | **[Output_options]**  | **Type**  | **Default**  | **Valid range**           | **Description**  |
   | stat_freq             | int   | 0         |                                  | Frequency in timesteps at which to print block stats  |
   | output_freq           | int   | 0         |                                  | Frequency in timesteps at which to store the solution  |
   | save_state_freq       | int   | 0         |                                  | Frequency in timesteps at which to save the state vector  |
   | output_dir            | cs-str  | results  |                                 | Directory where to store all the output  |
   | base_output_file      | cs-str  | out     |                                  | Name of file where to store the solution  |
   | store_total_time      | str_to_bool  | False  |                              | Whether to output total runtime in seconds to a file  |
   | output_format         | lc-str  | netcdf  | {netcdf, fst, zarr}              | Cubed-sphere output format. netcdf requires netCDF4; fst additionally requires the external rmn and georef packages. Cartesian output uses its image writer regardless of this setting.  |
| | | | | |
 | **[Post_processing]**  | **Type**  | **Default**  | **Valid range**          | **Description**  |
   | enable_schar_mountain  | str_to_bool  | False  |                             | Enable Schar wave mountains to grow (stabilisation issue)  |
   | schar_mountain_longitude  | float  | [none]  |                               | Mountain longitude center point (radians)  |
   | schar_mountain_lattitude  | float  | [none]  |                               | Mountain latitude center point (radians)  |
   | schar_mountain_height  | float  | [none]  |                                  | Peak height of the mountain range (m)  |
   | schar_mountain_radius  | float  | [none]  |                                  | Mountain radius (meters)  |
   | schar_mountain_length  | float  | [none]  |                                  | Mountain wavelength (meters)  |
   | schar_mountain_step   | int   | 0         | [0, inf]                         | Number of step of interpolation, 0 is instantaneous  |

The Euler acoustic solver scales velocity-jump pressure dissipation by M0*(2-M0), where M0 is the interface Mach number limited to [riemann_mach_cutoff, 1]. The cutoff defaults to 0.3. The pressure-jump velocity correction remains unscaled.

Full and complementary Euler Jacobian actions automatically use compiled PyTorch calculations on GPU and eager calculations on CPU. First use on GPU incurs compilation. DFR derivatives retain dense matrix products as a fallback when the compiler specialization cache is exhausted.
