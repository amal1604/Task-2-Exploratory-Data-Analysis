
import pandas as pd

df = pd.read_csv("DATA/Titanic-Dataset.csv")

print("\nFIRST FIVE ROWS:")
print(df.head())

print("\nDATASET SHAPE:")
print(df.shape)

print("\nDATASET INFORMATION:")
df.info()


print("\nSUMMARY STATISTICS:")
print(df.describe())

print("\nMEDIAN VALUES:")
print(df.median(numeric_only=True))

print("\nMODE VALUES:")
print(df.mode().iloc[0])


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 5))
sns.histplot(df["Age"].dropna(), bins=20, kde=True)

plt.title("Distribution of Passenger Age")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.show()

plt.figure(figsize=(8, 5))
sns.histplot(df["Fare"], bins=30, kde=True)

plt.title("Distribution of Passenger Fare")
plt.xlabel("Fare")
plt.ylabel("Number of Passengers")

plt.show()


plt.figure(figsize=(8, 5))

sns.boxplot(x=df["Age"])

plt.title("Boxplot of Passenger Age")
plt.xlabel("Age")

plt.show()


plt.figure(figsize=(8, 5))

sns.boxplot(x=df["Fare"])

plt.title("Boxplot of Passenger Fare")
plt.xlabel("Fare")

plt.show()


sns.pairplot(
    df,
    vars=["Age", "Fare", "Pclass", "SibSp", "Parch"],
    hue="Survived",
    corner=True
)

plt.suptitle("Pairplot of Titanic Dataset", y=1.02)

plt.show()


plt.figure(figsize=(10, 7))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Titanic Dataset")

plt.show()




print("\nSURVIVAL COUNT:")
print(df["Survived"].value_counts())


print("\nSURVIVAL RATE BY GENDER:")
print(df.groupby("Sex")["Survived"].mean())


print("\nSURVIVAL RATE BY PASSENGER CLASS:")
print(df.groupby("Pclass")["Survived"].mean())


print("\nSURVIVAL RATE BY AGE GROUP:")

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teenager", "Adult", "Middle-aged", "Senior"]
)

print(df.groupby("AgeGroup", observed=False)["Survived"].mean())


plt.figure(figsize=(7, 5))

sns.barplot(data=df, x="Sex", y="Survived")

plt.title("Survival Rate by Gender")
plt.ylabel("Survival Rate")

plt.show()


plt.figure(figsize=(7, 5))

sns.barplot(data=df, x="Pclass", y="Survived")

plt.title("Survival Rate by Passenger Class")
plt.ylabel("Survival Rate")

plt.show()



# STEP 7: FEATURE-LEVEL INFERENCES

print("\n========== FEATURE-LEVEL INFERENCES ==========")

print("\n1. SURVIVAL BY GENDER:")
print(df.groupby("Sex")["Survived"].mean() * 100)

print("\n2. SURVIVAL BY PASSENGER CLASS:")
print(df.groupby("Pclass")["Survived"].mean() * 100)

print("\n3. SURVIVAL BY AGE GROUP:")
print(df.groupby("AgeGroup", observed=False)["Survived"].mean() * 100)

print("\n4. MEDIAN FARE BY PASSENGER CLASS:")
print(df.groupby("Pclass")["Fare"].median())

print("\n5. SURVIVAL BY EMBARKATION LOCATION:")
print(df.groupby("Embarked")["Survived"].mean() * 100)

print("\n========== ANALYSIS COMPLETED ==========")
