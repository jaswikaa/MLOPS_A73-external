import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("set4_air_quality.csv")
print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nSummary:\n", df.describe(include="all"))
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate records:", df.duplicated().sum())

counts = df["air_quality"].value_counts().reindex(["good", "moderate", "poor"])
plt.figure(figsize=(6, 4))
plt.bar(counts.index, counts.values)
plt.title("Air Quality Category Distribution")
plt.xlabel("Air quality")
plt.ylabel("Number of records")
plt.tight_layout()
plt.savefig("artifacts/class_distribution.png")
plt.close()

plt.figure(figsize=(7, 4))
df.boxplot(column="pm25", by="air_quality", grid=False)
plt.title("PM2.5 by Air Quality")
plt.suptitle("")
plt.xlabel("Air quality")
plt.ylabel("PM2.5")
plt.tight_layout()
plt.savefig("artifacts/pm25_vs_air_quality.png")
plt.close()
