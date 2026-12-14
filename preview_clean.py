import pandas as pd
df = pd.read_csv('data/clean.csv')
print('Shape:', df.shape)
print('Nombre de colonnes:', len(df.columns))
print()
print('Colonnes:')
for c in df.columns:
    print(' -', c)
print()
print('Apercu (5 lignes, colonnes cles):')
cols = ['title', 'price', 'brand', 'cpu', 'cpu_generation', 'ram_gb', 'storage_gb', 'storage_type', 'screen_inch', 'gpu', 'os', 'condition']
for i, row in df.head(5).iterrows():
    vals = []
    for c in cols:
        v = str(row[c])[:35].encode('ascii', 'ignore').decode('ascii')
        vals.append(v)
    print(' | '.join(vals))