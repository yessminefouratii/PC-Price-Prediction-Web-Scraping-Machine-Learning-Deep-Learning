import pandas as pd
df = pd.read_csv('data/raw.csv')
print('Shape:', df.shape)
print('Colonnes:', list(df.columns))
print('Prix non vides:', int(df['price'].notna().sum()), '/', len(df))
print()
for i, row in df.head(5).iterrows():
    t = str(row['title'])[:50].encode('ascii', 'ignore').decode('ascii')
    p = str(row['price']) if pd.notna(row['price']) else 'N/A'
    cur = row['currency']
    print(str(i+1) + '. ' + t + '  |  ' + p + ' ' + str(cur))