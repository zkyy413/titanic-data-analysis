import pandas as pd
import matplotlib.pyplot as mp
import seaborn as sns

df = pd.read_csv("titanic_cleaned.csv")


# analisis 1: keselamatan sesuai gendre

## pertanyaan : apakah tingkat keselamatan perempuan lebih tinggi dibandingkan laki-laki?
jumlah_penumpang = df['Sex'].value_counts()
print(f"jumlah penumpang sesuai gendre : \n{jumlah_penumpang}")
penumpang_selamat = df.groupby("Sex")["Survived"].sum()
print(f"jumlah penumpang yang selamat : \n{penumpang_selamat}")
persentase_keselamatan = df.groupby("Sex")["Survived"].mean() * 100
print(f"persentase keselamatan sesuai gendre : \n{persentase_keselamatan.round(2)}")

# analisis 2 : keselamatan berdasarkan kelas penumpang

## pertanyaan : kelas penumpang manakah yang memiliki tingkat keselamatan paling tinggi?
kelas_penumpang = df["Pclass"].value_counts()
print(f"jumlah penumpang disetiap kelas : \n{kelas_penumpang}")
kelas_selamat = df.groupby("Pclass")["Survived"].sum()
print(f"jumlah penumpang selamat berdasarkan kelas : \n{kelas_selamat}")
persentase_Pclass = df.groupby("Pclass")["Survived"].mean() * 100
print(f"persentase keselamatan sesuai kelas penumpang : \n{persentase_Pclass.round(2)}")





