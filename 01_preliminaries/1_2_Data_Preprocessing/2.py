"""
Exercise 2: Comparing imputation strategies. Impute the missing entries in NumRooms under
three different schemes: (i) mean imputation, (ii) median imputation, and (iii) mean
imputation augmented with a binary NumRooms_isna indicator column.
    1. For both mean imputation and median imputation, compute the sample mean
    and sample standard deviation of the filled NumRooms column, compare them
    against the mean and standard deviation of the 7 originally observed values, and
    explain why the standard deviation changes in the direction it does.
    2. Suppose that in a larger real‑estate dataset, NumRooms goes unreported primarily
    for luxury mansions. What room count does a model see for those mansions
    under mean imputation alone? Explain how a linear model (which predicts price
    as a weighted sum of the input columns plus a bias) can use the extra NumRooms_-
    isna indicator column to compensate for that systematic understatement.
    3. State clearly what statistical assumption each of the three treatments (deletion,
    mean imputation alone, and imputation with an indicator) makes about the
    mechanism causing values to go missing.
"""

import os

import pandas as pd

os.makedirs(os.path.join("..", "data"), exist_ok=True)
data_file = os.path.join("..", "data", "house_tiny.csv")
with open(data_file, "w") as f:
    f.write("""NumRooms,RoofType,Area,Price
  3,Slate,1500,210000
  ,Tile,2100,290000
  2,,850,127500
  4,Slate,1940,258000
  ,,1200,168000
  3,Tile,1650,225000
  5,Slate,2600,375000
  2,,900,142000
  ,Tile,1750,240000
  4,,2050,295000""")

data = pd.read_csv(data_file)
data["NumRooms"] = pd.to_numeric(data["NumRooms"], errors="coerce")

obs = data["NumRooms"].dropna()

numrooms_mean = data["NumRooms"].fillna(obs.mean())

numrooms_median = data["NumRooms"].fillna(obs.median())

data_with_ind = data.copy()
data_with_ind["NumRooms_isna"] = data_with_ind["NumRooms"].isna().astype(int)
data_with_ind["NumRooms"] = data_with_ind["NumRooms"].fillna(obs.mean())

for name, s in [
    ("Observed (7)", obs),
    ("Mean imputed (10)", numrooms_mean),
    ("Median imputed (10)", numrooms_median),
    ("Mean imputed + indicator (10)", data_with_ind["NumRooms"]),
]:
    print(f"{name:30s} | mean = {s.mean():.4f} | std (ddof=1) = {s.std(ddof=1):.4f}")

# Conclusion 1: Inserting 3 missing values ​​exactly at the center of the distribution (the mean of 3.2857 or the median of 3.0)
# results in these new data points having zero (or very small) deviation from the mean. The numerator in the variance formula
# does not increase, while the denominator, $n - 1$, grows from 6 to 9. Consequently, the standard deviation decreases
# (from 1.1127 to 0.9085 when using the mean, and to 0.9189 when using the median).

# Conclusion 2: When using simple mean imputation, the model perceives every residence with missing data as having 3.29 rooms
#  (the average for typical homes), which systematically underestimates their size.
# In linear regression, the model can use the NumRooms_isna indicator to adjust for this bias. The indicator allows the model
# to learn a separate weight for homes with missing room counts, effectively capturing the fact that these homes are likely
# larger (luxury mansions) than the mean-imputed value suggests.

# Conclusion 3: The three treatments make different assumptions about the missing data mechanism:
# - Deletion assumes that the missing data is Missing Completely at Random (MCAR), meaning that the missingness is unrelated to any observed or unobserved data.
# - Mean imputation assumes that the missing data is Missing at Random (MAR), meaning that the missingness can be explained by the observed data,
#  and that the mean of the observed data is a reasonable estimate for the missing values.
# - Imputation with an indicator assumes that the missing data is Missing Not at Random (MNAR), meaning that the missingness is related to
# the unobserved data itself and that the indicator can help the model account for this systematic bias by providing additional information about the missingness.
