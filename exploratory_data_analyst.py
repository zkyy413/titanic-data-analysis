import pandas as pd
import matplotlib.pyplot as mp
import seaborn as sns

df = pd.read_csv("titanic_cleaned.csv")


# analisis 1: keselamatan sesuai gendre
## pertanyaan : apakah tingkat keselamatan perempuan lebih tinggi dibandingkan laki-laki?

print(df['Sex'].value_counts())
print(df.groupby("Sex")["Survived"].sum())


