# Stroke prediction assignment
# Abdelrahman

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

# ---------- part 1 ----------
df = pd.read_csv("healthcare-dataset-stroke-data.csv")
print(df.head())
df.info()
print(df.describe())

# ---------- part 2 ----------
sns.countplot(x="stroke", data=df)
plt.title("stroke count")
plt.show()

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.countplot(x="gender", hue="stroke", data=df, ax=ax[0])
sns.countplot(x="work_type", hue="stroke", data=df, ax=ax[1])
sns.countplot(x="smoking_status", hue="stroke", data=df, ax=ax[2])
ax[0].set_title("Gender vs Strok")
plt.show()

# drop Other gender
df = df[df["gender"] != "Other"]

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df["age"], kde=True, ax=ax[0])
sns.histplot(df["avg_glucose_level"], kde=True, ax=ax[1])
sns.histplot(df["bmi"], kde=True, ax=ax[2])
plt.show()

corr = df[["age", "avg_glucose_level", "bmi", "stroke"]].corr()
sns.heatmap(corr, annot=True)
plt.show()

# ---------- part 3 ----------
df.isnull().sum()          # (bug: no print here so nothing shows in a .py file)

df["bmi"] = df["bmi"].fillna(df["bmi"].mean())
print(df.isnull().sum())

print("duplicates:", df.duplicated().sum())
df.drop_duplicates()       # (bug: forgot df = so nothing is removed)

df = df.drop("id", axis=1)

sns.boxplot(x=df["avg_glucose_level"])
plt.show()

q1 = df["avg_glucose_level"].quantile(0.25)
q3 = df["avg_glucose_level"].quantile(0.75)
iqr = q3 - q1
df = df[df["avg_glucose_level"] < q3 + 1.5 * iqr]   # only removed the high ones
print("rows after outliers:", len(df))

# ---------- part 4 ----------
df["gender"] = df["gender"].map({"Male": 0, "Female": 1})
df["ever_married"] = df["ever_married"].map({"No": 0, "Yes": 1})
df["Residence_type"] = df["Residence_type"].map({"Rural": 0, "Urban": 1})

df = df.reset_index()      # (bug: no drop=True so a new 'index' column appears)

df = pd.get_dummies(df, columns=["work_type", "smoking_status"])
df = df.astype(int)

print(df.columns)

# ---------- part 5 ----------
X = df.drop("stroke", axis=1)
y = df["stroke"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# ---------- part 6 ----------
cols = ["age", "avg_glucose_level", "bmi"]
scaler = StandardScaler()
X_train[cols] = scaler.fit_transform(X_train[cols])
X_test[cols] = scaler.transform(X_test[cols])

# ---------- part 7 ----------
print(y_train.value_counts())

train = X_train.copy()
train["stroke"] = y_train
no = train[train["stroke"] == 0]
yes = train[train["stroke"] == 1]

yes_more = resample(yes, replace=True, n_samples=len(no), random_state=42)
train2 = pd.concat([no, yes_more])

print(train2["stroke"].value_counts())
sns.countplot(x="stroke", data=train2)
plt.title("after balancing")
plt.show()

# ---------- conclusion ----------
print("""
High risk patient: Mr Ahmed, 68 years old, married, has hypertension and
heart disease, high glucose (over 120), bmi about 30, former smoker.

What I found:
- only about 5% of patients have stroke so the data is imbalanced
- age is the most important factor
- hypertension, heart disease and glucose also matter
- bmi had missing values, I filled them with the mean
- I dropped id and Other gender, did one hot encoding, split 80/20,
  scaled age glucose bmi and balanced the train data with oversampling
""")
