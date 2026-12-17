# Testeren

`Test_set.pickle` contains the evaluation dataset used to benchmark the localization methods. Each row is one measurement:

| Column | Description | Shape |
| ------ | ----------- | ----- |
| `P`    | Ground-truth position `[x, y, z]` in meters | `(3,)` |
| `P_0`  | Initial trilateration estimate `[x, y, z]` in meters | `(3,)` |
| `CIR`  | Measured complex CIR across the 4 anchors | `(4, N)` |

## Loading the dataset

```python
import numpy as np
import pandas as pd

df = pd.read_pickle("Test_set.pickle")

P = np.vstack(df["P"].to_numpy())
P_0 = np.vstack(df["P_0"].to_numpy())
cir_0 = np.asarray(df["CIR"].iloc[0])  # (4, N)
```

## Saving evaluation results

When evaluating a method, keep `P`, `P_0`, and `CIR` untouched and append `P_EST` (estimated `[x, y, z]`) and `T_span` (runtime in seconds):

```python
import time
import numpy as np
import pandas as pd

df = pd.read_pickle("Test_set.pickle")
p_est_list, t_span_list = [], []

for _, row in df.iterrows():
    t0 = time.perf_counter()
    p_est = estimate_position(np.asarray(row["P_0"]), np.asarray(row["CIR"]))
    t_span_list.append(time.perf_counter() - t0)
    p_est_list.append(np.asarray(p_est, dtype=float))

out = df.copy()
out["P_EST"] = p_est_list
out["T_span"] = t_span_list
out.to_pickle("result.pickle")
```
