import pandas as pd
from fontTools.subset import subset

#data loading
df = pd.read_csv("/Users/cynthia/PycharmProjects/dataMiningProject/data/online_retail_II.csv", encoding='ISO-8859-1')

#filter out key data
df.dropna(subset=['Invoice', 'Description'], inplace=True)
df = df[~df['Invoice'].astype(str).str.startswith('C')] #removing canceled invoices
df = df[df['Quantity'] > 0] #removing negative quantities
df = df[df['Country'] == 'United Kingdom'] #limited to a single one market

#grouping into basket format
basket = df.groupby(['Invoice', 'Description'])['Quantity'].sum().unstack().fillna(0)

#converting quantities into binary
basket = basket.map(lambda x: 1 if x > 0 else 0)

print(basket.head())