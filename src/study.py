"""Paired property-level and ZIP-held-out evaluation of local housing and listing features."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE
sys.path.insert(0,str(OLD))
from median_model import inputs,cases,run,select,KFold,GroupKFold,SEEDS,np,pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import joblib
from workbook_data import inputs, table

def pool_for(x,im,flags,new):
    previous=[c for c in cases(x,im,flags) if c[1]=='kernel']
    equipment=new.iloc[:,:-5].to_numpy()
    seasonal=np.sqrt(new.seasonal.fillna(0))
    census=np.column_stack([np.log(new.gross.fillna(1250)/1250)/.35,
                            np.log(new.bedroom_rent.fillna(1500)/1500)/.4,
                            seasonal/.20,new.vacant.fillna(.12)/.18,
                            (new.year.fillna(1970)-1970)/30])
    location=census@census.T/census.shape[1]
    contents=equipment@equipment.T
    # A market interaction allows the square-footage premium to vary between markets.
    size=np.log(x['Area (sq ft)']/1400)
    premium=np.column_stack([size*(x.ZHVI-np.log(320000))/.25,size*seasonal/.15])
    mixed=location+premium@premium.T
    candidates=list(previous)
    for name,family,k,reg,anchor,loss in previous:
        if ' | text 0.25' not in name and ' | text 1.0' not in name: continue
        for variant,added in [('Census',location),('Equipment',contents*.5),('Both',mixed+contents*.5)]:
            candidates.append((variant+' :: '+name,family,k+added,reg,anchor,loss))
    return candidates
