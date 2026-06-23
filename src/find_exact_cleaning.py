import pandas as pd
import itertools

df = pd.read_csv('data/hypothyroid.csv')
df['binaryClass'] = df['Class'].apply(lambda x: 1 if 'hypothyroid' in str(x) else 0)

df_clean = df.drop_duplicates()

cols_with_missing = ['age', 'sex', 'TSH', 'T3', 'TT4', 'T4U', 'FTI']

found = False
for r in range(1, len(cols_with_missing) + 1):
    for comb in itertools.combinations(cols_with_missing, r):
        # Case 1: drop duplicates first, then dropna
        df_temp = df_clean.dropna(subset=list(comb))
        counts = df_temp['binaryClass'].value_counts()
        if counts.get(0, 0) == 3389 and counts.get(1, 0) == 272:
            print(f"MATCH (dup first) on dropna {comb}: {dict(counts)}")
            found = True
            
        # Case 2: dropna first, then drop duplicates
        df_temp2 = df.dropna(subset=list(comb)).drop_duplicates()
        counts2 = df_temp2['binaryClass'].value_counts()
        if counts2.get(0, 0) == 3389 and counts2.get(1, 0) == 272:
            print(f"MATCH (dropna first) on dropna {comb}: {dict(counts2)}")
            found = True

if not found:
    print("No exact match found in combinations of missing columns.")
    # Let's check what counts we get if we just drop duplicates and see if we can force the target size
    # or if we should just report what we found and proceed.
