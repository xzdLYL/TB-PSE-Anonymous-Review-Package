# Local Validation

The anonymous review package was tested with the released de-identified subset.

Command:

```bash
python src/train_demo.py --epochs 300 --seed 10
python src/evaluate_demo.py
```

Observed local output on the de-identified test split:

| Metric | Value |
|---|---:|
| RMSE | 0.040951 |
| MRE | 0.017841 |
| Mean predicted STD | 0.032922 |
| Approx. 80% interval coverage | 0.690972 |
| Approx. 95% interval coverage | 0.850260 |

These values are intended only as a sanity check for the compact anonymous subset. They are not the full manuscript-scale results.
