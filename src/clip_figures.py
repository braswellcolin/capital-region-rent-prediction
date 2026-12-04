"""Matplotlib charts from the CLIP scores computed during this run."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import softmax

HERE=OUTPUT
DATA=Path(__file__).resolve().parents[1]/'data'/'clip'
DATA=Path(os.environ.get('RENT_CLIP_DATA',str(DATA)))
data=np.load(DATA/'per_photo.npz')
# Locate the same Property 10 kitchen photo used throughout the report.
row=np.flatnonzero(data['keys']=='prop10_007')
assert len(row)==1
i=int(row[0])
rooms=np.array(['Kitchen','Bathroom','Living room','Bedroom','House exterior',
                'Yard','Garage','Basement','Floor plan'])
# Display relative scores among room prompts, not calibrated probabilities of correctness.
weights=softmax(100*data['similarity'][i,:9])*100
order=np.argsort(-weights)[:8]
fig,ax=plt.subplots(figsize=(7,4.5))
bars=ax.barh(rooms[order],weights[order])
ax.invert_yaxis()
ax.bar_label(bars,fmt='%.1f%%',padding=4)
ax.set_xlim(0,65)
ax.set_xlabel('Relative CLIP room score (%)')
ax.set_title('Room scores for Property 10 kitchen photo')
ax.grid(axis='x',alpha=.25)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(HERE/'CLIP kitchen room scores.png',dpi=250)
plt.close(fig)

# Positive appearance scores favor the first description; negative scores favor the second.
directions=np.load(DATA/'prompt_vectors.npz')
raw=data['emb'][i]@directions['directions'].T
first=data['similarity'][i,9]-data['similarity'][i,10]
values=np.r_[first,raw[[5,6,9,10,12]]]
labels=['Modern cabinets vs dated cabinets','Stone counters vs laminate counters',
        'Stainless steel vs white appliances','Wood flooring vs worn carpet/vinyl',
        'Bright room vs dim room','Luxury finishes vs basic finishes']
fig,ax=plt.subplots(figsize=(9,4.8))
bars=ax.barh(labels,values)
ax.invert_yaxis()
ax.axvline(0,color='black',lw=1)
ax.set_xlim(-.025,.035)
ax.bar_label(bars,labels=[f'{v:+.4f}' for v in values],padding=4,fontsize=9)
ax.set_xlabel('CLIP similarity difference (positive favors first description)')
ax.set_title('Appearance scores for Property 10 kitchen photo')
ax.grid(axis='x',alpha=.25)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(HERE/'CLIP kitchen appearance.png',dpi=250)
plt.close(fig)

# The confusion matrix compares fresh CLIP classifications with the reviewed reference labels.
c=pd.read_csv(HERE/'CLIP room confusion.csv',index_col=0)
fig,ax=plt.subplots(figsize=(6,5))
im=ax.imshow(c.to_numpy(),cmap='Blues',vmin=0)
ax.set_xticks(range(4),[x.capitalize() for x in c.columns])
ax.set_yticks(range(4),[x.capitalize() for x in c.index])
ax.set_xlabel('CLIP predicted room')
ax.set_ylabel('Reviewed room label')
ax.set_title('CLIP room identification: 1,827 photos from 150 homes')
for a in range(4):
 for b in range(4):
  value=int(c.iloc[a,b])
  ax.text(b,a,str(value),ha='center',va='center',color='white' if value>180 else 'black')
fig.colorbar(im,ax=ax,label='Number of photos')
fig.tight_layout()
fig.savefig(HERE/'CLIP room confusion.png',dpi=250)
plt.close(fig)
print(dict(zip(labels,map(float,values))))
