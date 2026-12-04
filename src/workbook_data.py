"""Join current listing and ZIP research data with freshly computed CLIP features."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

DATA=Path(__file__).resolve().parents[1]/'data'

def table(name):
    # Prepared flags are matched by property ID, not by their spreadsheet row positions.
    files={'Amenities':'amenities.csv','Equipment':'equipment.csv'}
    return pd.read_csv(DATA/files[name],index_col='Property ID')

def inputs():
    # Read the original listing information and preserve ZIP codes as text.
    homes=pd.read_excel(DATA/'rental_data.xlsx',sheet_name='Properties',dtype={'ZIP code':str}).set_index('Property ID')
    research=pd.read_excel(DATA/'Housing research.xlsx',sheet_name='ZIP research',dtype={'ZIP code':str}).set_index('ZIP code')
    # Attach the prepared HUD, Zillow and coordinate values using each listing's ZIP code.
    homes=homes.join(research,on='ZIP code',validate='many_to_one').rename(columns={'HUD 2 bedrooms':'HUD 2BR','Zillow home value ($)':'ZHVI','Zillow monthly rent ($)':'ZORI'})
    # Choose the bedroom-specific HUD benchmark, using the published four-or-more category when needed.
    labels=['HUD studio','HUD 1 bedroom','HUD 2BR','HUD 3 bedrooms','HUD 4+ bedrooms']
    homes['HUD by bedrooms']=[r[labels[min(4,int(r.Bedrooms))]] for _,r in homes.iterrows()]
    # Select the final 150 homes in the fixed evaluation order and attach their description flags.
    text=pd.read_csv(DATA/'listing_text.csv',index_col='Property ID')
    x=homes.loc[text.index].rename(columns={'Monthly rent (USD)':'rent','Latitude':'lat','Longitude':'lon','HUD by bedrooms':'hud_beds'})
    # Use logarithms for market values so proportional differences have comparable scales.
    for name in ('HUD 2BR','ZHVI','ZORI'): x[name]=np.log(x[name])
    x=x.drop(columns=['Listing link']).join(text)
    # Require the photo features created earlier by this run instead of using old cached vectors.
    rebuilt=os.environ.get('RENT_PHOTO_FEATURES')
    if not rebuilt:
        raise RuntimeError('Run run_project.py first so CLIP features are computed from the photographs.')
    with np.load(rebuilt) as fresh:
        if list(fresh['ids'])!=list(x.index): raise ValueError('Photo IDs do not match listing IDs')
        # Attach the new phrase scores and photo vectors after verifying matching property IDs.
        for i in range(fresh['semantic'].shape[1]): x[f'clip_{i}']=fresh['semantic'][:,i]
        names=['staging','setting','style','view','yard','counter','appliances','bath','bedroom','flooring','light','construction','finish']
        for i,name in enumerate(names): x['visual_'+name]=fresh['appearance'][:,i]
        images={k:fresh[k].copy() for k in ('mean','inside','ids')}
    return x,images
