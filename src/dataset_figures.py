"""Create four descriptive EDA plots for the final 150-home cohort."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = OUTPUT
PROJECT = Path(__file__).resolve().parents[1] / 'data'
homes = pd.read_excel(PROJECT/'rental_data.xlsx', sheet_name='Properties').set_index('Property ID')
ids = pd.read_csv(PROJECT/'listing_text.csv')['Property ID']
# Use the final modeling cohort rather than every row in the original listing workbook.
homes = homes.loc[ids]
assert len(homes) == 150 and homes.index.is_unique
rent = homes['Monthly rent (USD)']
area = homes['Area (sq ft)']
# Summarize the observed rents; these descriptive charts do not fit or test the rent model.
fig, ax = plt.subplots(figsize=(7,4.5))
ax.hist(rent, bins=np.arange(1000, 5501, 500), edgecolor='black')
ax.set_xlabel('Listed rent ($/month)')
ax.set_ylabel('Number of properties')
ax.set_title('Distribution of listed rents (150 homes)')
ax.set_xticks(np.arange(1000,5501,500))
ax.tick_params(axis='x', labelsize=9)
fig.tight_layout()
fig.savefig(HERE/'Rent histogram.png', dpi=250)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7,4.5))
ax.scatter(area,rent)
slope, intercept = np.polyfit(area,rent,1)
line = np.array([area.min(),area.max()])
ax.plot(line,slope*line+intercept,color='tab:orange',label='Linear trend')
ax.set_xlabel('Living area (sq ft)')
ax.set_ylabel('Listed rent ($/month)')
ax.set_title('Listed rent versus living area (150 homes)')
ax.set_xlim(0,4500)
ax.set_ylim(0,6000)
ax.legend()
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(HERE/'Rent versus area.png',dpi=250)
plt.close(fig)
fig, ax = plt.subplots(figsize=(7,4.5))
rng = np.random.default_rng(42)
counts = homes.groupby('Bedrooms').size().sort_index()
bedrooms = counts.index.to_numpy()
for bedroom in bedrooms:
    values = rent[homes.Bedrooms == bedroom]
    ax.scatter(bedroom + rng.uniform(-.10,.10,len(values)), values,
               s=28, color='tab:blue', alpha=.7)
medians = homes.groupby('Bedrooms')['Monthly rent (USD)'].median().reindex(bedrooms)
ax.plot(bedrooms,medians,'D--',color='tab:orange',label='Median rent')
ax.set_xticks(bedrooms,[f'{b:g}\n(n={counts[b]})' for b in bedrooms])
ax.set_xlabel('Bedrooms (number of homes shown below each group)')
ax.set_ylabel('Listed rent ($/month)')
ax.set_title('Listed rent by bedroom count (150 homes)')
ax.set_ylim(0,6000)
ax.legend()
ax.grid(axis='y',alpha=.25)
fig.tight_layout()
fig.savefig(HERE/'Rent by bedrooms.png',dpi=250)
plt.close(fig)

# Pearson correlation measures the direction and strength of each pair's linear relationship.
numeric = homes[['Monthly rent (USD)','Area (sq ft)','Bedrooms','Bathrooms']].rename(
    columns={'Monthly rent (USD)':'Rent','Area (sq ft)':'Living area'})
corr = numeric.corr()
fig, ax = plt.subplots(figsize=(6,5))
im = ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm')
ax.set_xticks(range(4),corr.columns)
ax.set_yticks(range(4),corr.index)
for i in range(4):
    for j in range(4):
        ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',
                color='white' if abs(corr.iloc[i,j])>.75 else 'black',fontsize=12)
ax.set_title('Relationships between numerical features')
fig.colorbar(im,ax=ax,label='Pearson correlation')
fig.tight_layout()
fig.savefig(HERE/'Feature correlations.png',dpi=250)
plt.close(fig)
corr.to_csv(HERE/'Feature correlations.csv')
print(corr.to_string())
print(counts.to_string())

# Save the numerical dataset summary alongside its plots.
summary = dict(n=len(homes),rent_mean=rent.mean(),rent_median=rent.median(),
               rent_min=rent.min(),rent_max=rent.max(),area_min=area.min(),
               area_max=area.max(),pearson_r=area.corr(rent),
               rents_1500_to_3500=int(rent.between(1500,3500).sum()))
# Convert NumPy scalar values to ordinary Python numbers for JSON.
summary = {key: value.item() if isinstance(value, np.generic) else value
           for key, value in summary.items()}
(HERE/'Summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
