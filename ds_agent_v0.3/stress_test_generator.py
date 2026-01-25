import pandas as pd
import numpy as np

def generate_dirty_dataset(rows=1000):
    np.random.seed(42)

    df = pd.DataFrame({
        "id": range(1, rows + 1),
        "age": np.random.randint(18, 60, size=rows),
        "salary": np.random.randint(30000, 120000, size=rows),
        "department": np.random.choice(["HR", "IT", "Sales", "Finance"], size=rows),
        "constant_col": "SAME",
        "mixed_year": np.random.choice(
            ["2020", "2021", "unknown", "N/A", "2022"], size=rows
        ),
        "high_card_col": [f"user_{i}" for i in range(rows)]
    })

    # Introduce missing values
    df.loc[df.sample(frac=0.25).index, "salary"] = np.nan
    df.loc[df.sample(frac=0.6).index, "department"] = np.nan

    # Add duplicates
    duplicates = df.sample(50)
    df = pd.concat([df, duplicates], ignore_index=True)

    return df


if __name__ == "__main__":
    dirty_df = generate_dirty_dataset(1000)
    dirty_df.to_csv("synthetic_dirty_data.csv", index=False)
    print("✅ Generated synthetic_dirty_data.csv")
