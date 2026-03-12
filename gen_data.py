import numpy as np
import pandas as pd
import os

os.makedirs("../data", exist_ok=True)

np.random.seed(42)
n = 60
groups = ["EB"] * 20 + ["LB"] * 20 + ["MC"] * 20

df = pd.DataFrame({
    "participant_id": [f"P{i+1:03d}" for i in range(n)],
    "group": groups,
    "age": np.random.randint(20, 40, n),
    "education": np.random.randint(12, 22, n),
    "language_score": np.round(np.random.uniform(55, 100, n), 1),
    "age_of_acquisition": np.random.randint(0, 20, n),
    "years_bilingual": np.random.randint(1, 30, n),
    "proficiency_l1": np.round(np.random.uniform(70, 100, n), 1),
    "proficiency_l2": np.round(np.random.uniform(40, 100, n), 1),
})

df.to_csv("../data/data.tsv", sep="\t", index=False)
print(f"Saved data.tsv ({n} rows)")

fmri = np.random.uniform(0.1, 0.9, (n, 20, 20)).astype(np.float32)
for i in range(n):
    fmri[i] = (fmri[i] + fmri[i].T) / 2
    np.fill_diagonal(fmri[i], 1.0)
np.save("../data/fmri.npy", fmri)
print(f"Saved fmri.npy shape={fmri.shape}")
