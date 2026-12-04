"""Read the project's master workbook in original training order."""
from pathlib import Path
from functools import lru_cache
import os
import pandas as pd
import numpy as np

WORKBOOK = Path(__file__).resolve().parents[1] / 'data' / 'Feature archive.xlsx'

@lru_cache(maxsize=1)
def book():
    return pd.ExcelFile(WORKBOOK)

def table(name):
    return book().parse(name, dtype={'ZIP code':str}).set_index('Property ID')

def inputs():
    project = WORKBOOK.parent
    homes = pd.read_excel(project/'rental_data.xlsx',sheet_name='Properties',dtype={'ZIP code':str}).set_index('Property ID')
    research = pd.read_excel(project/'Housing research.xlsx',sheet_name='ZIP research',dtype={'ZIP code':str}).set_index('ZIP code')
    homes = homes.join(research,on='ZIP code',validate='many_to_one').rename(columns={'HUD 2 bedrooms':'HUD 2BR','Zillow home value ($)':'ZHVI','Zillow monthly rent ($)':'ZORI'})
    labels = ['HUD studio','HUD 1 bedroom','HUD 2BR','HUD 3 bedrooms','HUD 4+ bedrooms']
    homes['HUD by bedrooms'] = [row[labels[min(4,int(row.Bedrooms))]] for _,row in homes.iterrows()]
    scores = table('Photo and text scores')
    homes['Use in model'] = homes.index.isin(scores.index)
    x = homes.loc[scores.index].rename(columns={'Monthly rent (USD)':'rent','Latitude':'lat',
                                                'Longitude':'lon','HUD by bedrooms':'hud_beds'})
    for col in ['HUD 2BR','ZHVI','ZORI']:
        x[col] = np.log(x[col])
    x = x.drop(columns=['Listing link','Use in model']).join(scores).join(table('Assessments')).join(table('Appearance'))
    images = {key:table(key+' photo vector').loc[x.index].to_numpy(dtype=np.float32)
              for key in ['mean','inside']}
    rebuilt = os.environ.get('RENT_PHOTO_FEATURES')
    if rebuilt:
        with np.load(rebuilt) as fresh:
            if list(fresh['ids']) != list(x.index):
                raise ValueError('Rebuilt photo IDs do not match the modeling rows.')
            for i in range(fresh['semantic'].shape[1]):
                x[f'clip_{i}'] = fresh['semantic'][:, i]
            names = ['staging','setting','style','view','yard','counter','appliances','bath','bedroom','flooring','light','construction','finish']
            for i,name in enumerate(names):
                x['visual_'+name] = fresh['appearance'][:, i]
            images.update({k:fresh[k].copy() for k in ('mean','inside')})
    images['ids'] = x.index.to_numpy()
    return x, images
