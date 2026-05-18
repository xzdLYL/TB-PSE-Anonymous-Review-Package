# Data Statement

This review package contains a representative, de-identified subset derived from the study workflow. It includes only a few anonymized components and does not contain the full assembly or all component-level data.

## De-identification Measures

1. Sensor and field channels are renamed to generic indices.
2. Stress values are normalized; absolute physical magnitudes are not released.
3. Field labels are randomly sub-sampled from a few representative components and globally column-permuted, so no component identity or spatial node map is recoverable.
4. No coordinates, element connectivity, mesh topology, part names, material cards, fixture dimensions, or raw test files are included.
5. The measured sensor sequence is normalized and released only as a compact interface example.

## Intended Use

The subset supports technical reproducibility checks of:

- data loading,
- TB-PSE mean/variance prediction,
- probabilistic loss evaluation,
- basic uncertainty metrics.

It is not intended to reproduce the confidential full-scale finite element model or proprietary static-test setup.
