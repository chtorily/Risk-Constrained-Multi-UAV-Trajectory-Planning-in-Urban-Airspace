# Numerical Error Certificate

The bundled numerical certificate at `data/validation/numerical_error_certificate.json` (logical ID `r2-physical-cdf-risk-discrete-v1`, implementation ID `direct-erf-erfc-v1`) establishes IEEE-754 binary64 forward rounding enclosures over the discrete voxel domain (`voxel_size = 20.0 m`, `stddevs = {3.0, 5.0, 10.0, 20.0} m`, mean phases `{0.0, 0.5}`, `maximum_support_radius_sigma = 8.0`, `maximum_support_terms = 20,000`, `maximum_prior_agents = 120`).

Reference validation combines exact rational physical CDF intervals with 100-digit `mpmath` risk-aggregation checks:

- Bundled certificate upper bound: `max_abs_voxel_mass_error = 6.919638342652802e-16` (`<= 6.92e-16`).
- Regression guard: `tests/test_bundled_certificate_invariant.py` verifies certificate validity and enforces `<= 6.92e-16`.

## Commands

Validate the bundled certificate metadata and error bounds:

```bash
p3da certificate verify
```

Recompute and emit a fresh 100-digit `mpmath` certificate on the current machine:

```bash
p3da certificate verify --recompute --output verified_certificate.json
```
