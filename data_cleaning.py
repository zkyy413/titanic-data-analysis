import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv('train.csv')
print (df.head())

print ("ukuran dataset: ",df.shape)
print (df.info())
print (df.describe())
print (df.columns)

miss = df.isnull().sum()
print (f"jumlah data kosong : \n{miss}")

miss_persen= (df.isnull().sum() / len(df)) * 100
print(miss_persen)

print(df["Age"].describe())
print("mean age : ",df["Age"].mean())
print("median age : ", df["Age"].median())

print(df["Embarked"].value_counts())
print(df["Cabin"].value_counts().head(10))


df_clean = df.copy()

# Menangani Age
df_clean['Age'] = df_clean['Age'].fillna(
    df_clean['Age'].median()
)

# Menangani Embarked
df_clean['Embarked'] = df_clean['Embarked'].fillna(
    df_clean['Embarked'].mode()[0]
)

# Mengekstrak Deck dari Cabin
df_clean['Deck'] = df_clean['Cabin'].str[0]

# Menangani Deck kosong
df_clean['Deck'] = df_clean['Deck'].fillna('Unknown')

print(df_clean[['Age', 'Embarked', 'Cabin', 'Deck']].head(15))

print("\nMissing Value setelah cleaning:")

df_clean = df_clean.drop(columns=['Cabin'])

print(df_clean.isnull().sum())

# cek data duplikat
print("jumlah data duplikat : ", df_clean.duplicated().sum())
print(df_clean[df_clean.duplicated()])

kolom_numerik = ['Age', 'SibSp', 'Parch', 'Fare']
for kolom in kolom_numerik :
    Q1 = df_clean[kolom].quantile(0.25)
    Q3 = df_clean[kolom].quantile(0.75)

    IQR = Q3 - Q1

    batas_bawah = Q1 - 1.5*IQR
    batas_atas = Q3 + 1.5*IQR

    outlier = df_clean[
        (df_clean[kolom] < batas_bawah) |
        (df_clean[kolom] > batas_atas)
    ]

    print("kolom = ", kolom)
    print(f"batas bawah = {batas_bawah}")
    print(f"batas atas = {batas_atas}")
    print("jumlah outlier = ", len(outlier))


# visualisasi boxplot
    plt.figure(figsize=(8, 4))

    sns.boxplot(x=df_clean[kolom])

    plt.title(f'Boxplot {kolom}')
    plt.xlabel(kolom)

    plt.show()

print(df_clean.dtypes)
df_clean.info()

kolom_kategori = ['Sex', 'Embarked', 'Deck']

for kolom in kolom_kategori:
    print(f"\nKolom: {kolom}")
    print(df_clean[kolom].value_counts(dropna=False))

print("Umur negatif:")
print(df_clean[df_clean['Age'] < 0])

print("\nFare negatif:")
print(df_clean[df_clean['Fare'] < 0])

print("\nSibSp negatif:")
print(df_clean[df_clean['SibSp'] < 0])

print("\nParch negatif:")
print(df_clean[df_clean['Parch'] < 0])

print("Jumlah ID unik:", df_clean['PassengerId'].nunique())
print("Jumlah seluruh baris:", len(df_clean))

# Memeriksa missing value
print("Missing Value: ", df_clean.isnull().sum().sum())

print("Duplicate:", df_clean.duplicated().sum())

print("Ukuran Dataset:", df_clean.shape)

df_clean.to_csv('titanic_cleaned.csv', index=False)

print("Dataset berhasil disimpan!")
