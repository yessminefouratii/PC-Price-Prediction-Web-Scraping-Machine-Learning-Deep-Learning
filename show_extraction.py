import pandas as pd
df = pd.read_csv('data/clean.csv')
cols = ['title', 'brand', 'cpu', 'cpu_generation', 'ram_gb', 'storage_gb',
        'storage_type', 'screen_inch', 'gpu', 'os', 'condition', 'price']
for i, row in df.head(8).iterrows():
    print('--- Ligne', i+1, '---')
    for c in cols:
        v = str(row[c]).encode('ascii', 'ignore').decode('ascii')
        print('  ' + c + ':', v)
    print()