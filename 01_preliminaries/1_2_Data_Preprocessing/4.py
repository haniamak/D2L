"""
Exercise 4: Code Quantifying data leakage. In the main text, we imputed missing NumRooms entries
and standardized NumRooms and Area using the sample mean and standard deviation
computed across all 10 rows. Now partition data into a training set consisting of the
first 8 rows (data.iloc[:8]) and a test set consisting of the final 2 rows (data.iloc[8:]).
    1. Re‑run the preprocessing pipeline so that the imputation mean and the standard‑
    ization parameters (𝜇 and 𝜎) are computed exclusively on the 8 training rows, and
    then use those training parameters unchanged to impute and standardize both
    the training split and the test split. Compare the resulting standardized test rows
    against the values obtained when 𝜇 and 𝜎 were computed from all 10 rows.
    2. Explain precisely what information about the held‑out test homes leaked into the
    training features under the whole‑table recipe.
    3. Suppose a categorical or numerical feature happens to take a constant value
    across all training rows (so its training standard deviation is 𝜎 = 0), but varies
    on the test rows. What does the training‑only standardization formula (𝑥−𝜇)/𝜎
    produce on the training and test splits, and how should a robust preprocessing
    pipeline handle zero‑variance features?
"""

import pandas as pd

data_file = "../data/house_tiny.csv"
data = pd.read_csv(data_file)
data["NumRooms"] = pd.to_numeric(data["NumRooms"], errors="coerce")

cols = ["NumRooms", "Area"]

df_leak = data[cols].copy()
df_leak["NumRooms"] = df_leak["NumRooms"].fillna(df_leak["NumRooms"].mean())

mu_all = df_leak.mean()
sigma_all = df_leak.std(ddof=1)
df_leak_std = (df_leak - mu_all) / sigma_all


train = data.iloc[:8][cols].copy()
test = data.iloc[8:][cols].copy()


imp_mean_tr = train["NumRooms"].mean()
train["NumRooms"] = train["NumRooms"].fillna(imp_mean_tr)
test["NumRooms"] = test["NumRooms"].fillna(imp_mean_tr)

mu_tr = train.mean()
sigma_tr = train.std(ddof=1)


train_std = (train - mu_tr) / sigma_tr
test_std = (test - mu_tr) / sigma_tr

print("Test rows (whole-table / leaked):")
print(df_leak_std.iloc[8:].round(4))

print("\nTest rows (train-only / clean)")
print(test_std.round(4))

print("\nDifference (train-only - leaked)")
print((test_std - df_leak_std.iloc[8:]).round(4))

# Conclusion 1: In whole-table preprocessing, the test rows (iloc[8:]) shift mu and sigma slightly toward their own values,
#  making their standardized scores look slightly closer to 0 than they should. With train-only preprocessing, test rows
# are scaled strictly by the first 8 rows' statistics, giving slightly larger magnitudes.

# Conclusion 2: The mean and spread of the test homes leaked into the training features—specifically,
# row 9's NumRooms (4) affected the imputation mean, and rows 8-9's NumRooms and Area shifted the
# mu and sigma of every training row.

# Conclusion 3:
# Training: 0 / 0 = NaN.
# Test: 0 / 0 = NaN if equal to the constant, or infinity if different.
# Fix: Drop zero-variance columns during preprocessing, or replace sigma = 0 with 1.0 to avoid division by zero.
