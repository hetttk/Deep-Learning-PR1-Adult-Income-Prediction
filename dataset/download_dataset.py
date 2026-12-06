"""Download the Adult dataset from the UCI Machine Learning Repository."""
from pathlib import Path
import pandas as pd

OUTPUT = Path("adult.csv")

try:
    from ucimlrepo import fetch_ucirepo
except ImportError as exc:
    raise SystemExit(
        "ucimlrepo is not installed. Run: pip install -r requirements.txt"
    ) from exc

print("Requesting UCI Adult dataset (id=2)...")
adult = fetch_ucirepo(id=2)
features = adult.data.features.copy()
target = adult.data.targets.copy()

# Keep the target column and combine it with the feature table.
df = pd.concat([features, target], axis=1)
rename_map = {
    "education-num": "education.num",
    "marital-status": "marital.status",
    "capital-gain": "capital.gain",
    "capital-loss": "capital.loss",
    "hours-per-week": "hours.per.week",
    "native-country": "native.country",
}
df.rename(columns=rename_map, inplace=True)

# Clean whitespace but leave missing entries as missing for the notebook to handle.
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype("string").str.strip()

# UCI may expose the target under a different display label; standardize it.
if "income" not in df.columns:
    target_candidates = [c for c in df.columns if str(c).lower() in {"class", "target", "income"}]
    if target_candidates:
        df.rename(columns={target_candidates[-1]: "income"}, inplace=True)

if "income" not in df.columns:
    raise ValueError(f"Could not identify the income target column. Columns: {list(df.columns)}")

df.to_csv(OUTPUT, index=False)
print(f"Saved {OUTPUT.resolve()}")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("Please open the CSV once and confirm it contains the 'income' column before running the notebook.")
