# Data Files

## `deidentified_tbpse_subset.npz`

Arrays:

- `sensor_input`: normalized sensor features with shape `(n_samples, n_sensors)`.
- `field_target`: normalized field labels with shape `(n_samples, n_field_points)`, sampled from a few anonymized components only.
- `train_indices`: sample indices for training.
- `test_indices`: sample indices for evaluation.

The normalizers used to remove absolute physical magnitudes are not included.

## `deidentified_measured_sensors.csv`

Columns:

- `sample_index`
- `gauge_00`, `gauge_01`, ...

Values are normalized and do not contain physical units or sensor locations.

## Important

The field-point columns are anonymized and globally permuted. They should not be interpreted as physical node IDs, spatial coordinates, component identities, or the full assembly response.
