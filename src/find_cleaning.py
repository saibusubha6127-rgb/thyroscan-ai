import pandas as pd

df = pd.read_csv('data/hypothyroid.csv')
# Map targets
df['binaryClass'] = df['Class'].apply(lambda x: 1 if 'hypothyroid' in str(x) else 0)

# Remove duplicates
df_clean = df.drop_duplicates()

print("After basic drop duplicates:")
print(df_clean['binaryClass'].value_counts())

# Try dropping missing values in specific columns and see class counts
cols_with_missing = [c for c in df_clean.columns if df_clean[c].isna().sum() > 0 and c != 'TBG']
print(f"Columns with missing values (excluding TBG): {cols_with_missing}")

# Try single column dropna
for col in cols_with_missing:
    df_temp = df_clean.dropna(subset=[col])
    counts = df_temp['binaryClass'].value_counts()
    print(f"Dropna '{col}': {dict(counts)}")

# Try combinations or threshold
# Let's check if there's any standard combination, e.g. age, sex, etc.
import itertools
for r in range(1, 4):
    for comb in itertools.combinations(cols_with_missing, r):
        df_temp = df_clean.dropna(subset=list(comb))
        counts = df_temp['binaryClass'].value_counts()
        if counts.get(0, 0) == 3389 or counts.get(1, 0) == 272:
            print(f"MATCH on {comb}: {dict(counts)}")
