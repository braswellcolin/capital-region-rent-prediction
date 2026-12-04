"""Nested cross-validation of geography, photo similarity, and comparable-rental models."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

ROOT=Path(__file__).resolve().parent
SEEDS=(42,127,309)
def features(x,images):
    def matrix(*cols):
        return np.column_stack(cols)
    a=np.log(x['Area (sq ft)']/1400)
    beds=x.Bedrooms-3
    baths=x.Bathrooms-1.5
    v=x.ZHVI-np.log(320000)
    h=x['HUD 2BR']-np.log(1500)
    hb=np.log(x.hud_beds/1900)
    r=x.ZORI.fillna(np.log(1800))-np.log(1800)
    # Fixed reference values and distances allow application to new properties.
    geo=cdist(matrix(x.lat*111,x.lon*81),matrix(x.lat*111,x.lon*81))
    size_dist=cdist(matrix(a/.48,beds*.65,baths*.65),matrix(a/.48,beds*.65,baths*.65))
    market_dist=cdist(matrix(v/.42,h/.35),matrix(v/.42,h/.35))
    def linear(z): return z@z.T
    def cosine(z):
        z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9)
        return np.clip(z@z.T,-1,1)
    flags=x.filter(like=' mention').to_numpy(dtype=float)
    basic=linear(matrix(a/.4,beds/1.3,baths/.9,v/.5,h/.4,hb/.45,r/.4))
    for col,weight in [('Garage',.4),('Cooling type',.55),('Heating type',.25),('ZIP code',.25)]:
        c=x[col].to_numpy().astype(str)
        basic+=weight*(c[:,None]==c[None,:])
    basic+=.45*linear(flags)
    loc=np.exp(-geo/24)
    comparable=np.exp(-.5*(size_dist/1.5)**2-.5*(market_dist/1.7)**2)
    pooled=(cosine(images['mean'])+cosine(images['inside']))/2
    appearance=np.exp(-5*(1-pooled))
    semantic=linear(x[[f'clip_{i}' for i in range(9)]].to_numpy()/.09)/9
    photo=semantic+appearance
    visual_distance=np.maximum(0,1-pooled)
    anchors={'flat':np.full(len(x),2600.),
             'size & market':2600*np.exp(.5*a+.32*v+.06*beds+.09*baths),
             'HUD bedrooms':1.35*x.hud_beds.to_numpy()*np.exp(.32*a+.22*v)}
    return basic,loc,comparable,photo,geo,size_dist,market_dist,visual_distance,{k:np.asarray(v) for k,v in anchors.items()}

def build_cases(x,images):
    basic,loc,comp,photo,geo,sz,mkt,vis,anchors=features(x,images)
    cases=[]
    for anchor,mode,reg,loss in product(anchors,['structure','geography','geography + photos'],[.6,3.,12.],['dollars','log']):
        k=basic.copy()
        if mode!='structure':
            k+=1.5*loc+1.2*comp+.65*loc*comp
        if mode=='geography + photos':
            k+=2*photo
        cases.append((f'kernel | {anchor} | {mode} | {reg} | {loss}','kernel',k,reg,anchors[anchor],loss))
    for anchor,scale,visual in product(['size & market','HUD bedrooms'],[15.,45.],[0.,2.]):
        dist=geo/scale+sz*.75+mkt*.75+vis*visual
        weights=np.exp(-np.minimum(dist,45))
        cases.append((f'comparables | {anchor} | {scale} km | photo {visual}','comparables',weights,.7,anchors[anchor],'log'))
    return cases

def predict(case,y,tr,te):
    _,family,k,reg,anchor,loss=case
    target=np.log(y[tr]/anchor[tr]) if loss=='log' else y[tr]-anchor[tr]
    cross=k[np.ix_(te,tr)]
    if family=='comparables':
        w=cross
        residual=(w@target+reg*np.median(target))/(w.sum(axis=1)+reg)
    else:
        gram=k[np.ix_(tr,tr)]
        chol=cho_factor(gram+np.eye(len(tr))*reg,check_finite=False)
        coef,unit=cho_solve(chol,np.column_stack([target,np.ones(len(tr))]),check_finite=False).T
        offset=coef.sum()/unit.sum()
        residual=offset+cross@(coef-offset*unit)
    return anchor[te]*np.exp(residual) if loss=='log' else anchor[te]+residual

def inner_weights(cases,y,tr,seed):
    loss=np.zeros(len(cases))
    for a,b in KFold(3,shuffle=True,random_state=seed).split(tr):
        for j,c in enumerate(cases):
            loss[j]+=np.abs(y[tr[b]]-predict(c,y,tr[a],tr[b])).sum()/len(tr)
    # Average the leading settings to reduce sensitivity to small validation differences.
    rank=np.argsort(loss)
    sets={'Best single':[rank[0]],'Eight-model average':rank[:8]}
    for family in ('kernel','comparables'):
        sets[family]=[next(j for j in rank if cases[j][1]==family)]
    for mode in ('structure','geography','geography + photos'):
        sets[mode]=[next(j for j in rank if (' | '+mode+' | ') in cases[j][0])]
    sets['Balanced blend']=[*sets['kernel']]*3+sets['comparables']
    return loss,sets

def main():
    x=pd.read_csv(ROOT/'study_rows.csv',index_col='Property ID',dtype={'ZIP code':str})
    images=np.load(ROOT/'image_vectors.npz')
    assert list(x.index)==list(images['ids'])
    cases=build_cases(x,images)
    y=x.rent.to_numpy()
    records=[]; trials=[]
    for rep,seed in enumerate(SEEDS,1):
        for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(x),1):
            loss,sets=inner_weights(cases,y,tr,seed+fold)
            trials.extend((rep,fold,c[0],cost) for c,cost in zip(cases,loss))
            for method,sel in sets.items():
                pred=np.mean([predict(cases[j],y,tr,te) for j in sel],axis=0)
                records.extend((rep,fold,x.index[i],method,y[i],p) for i,p in zip(te,pred))
    out=pd.DataFrame(records,columns=['repeat','fold','property','method','actual','prediction'])
    out.to_csv(ROOT/'predictions.csv',index=False)
    pd.DataFrame(trials,columns=['repeat','fold','configuration','inner_MAE']).to_csv(ROOT/'tuning.csv',index=False)
    metrics=[]
    for (method,rep),g in out.groupby(['method','repeat']):
        assert len(g)==len(x) and g.property.is_unique
        metrics.append([method,rep,mean_absolute_error(g.actual,g.prediction),mean_squared_error(g.actual,g.prediction)**.5,r2_score(g.actual,g.prediction)])
    frame=pd.DataFrame(metrics,columns=['method','repeat','MAE','RMSE','R2'])
    frame.to_csv(ROOT/'repeat_metrics.csv',index=False)
    print(frame.groupby('method')[['MAE','RMSE','R2']].mean().sort_values('MAE'))
    loss,sets=inner_weights(cases,y,np.arange(len(y)),711)
    pd.DataFrame({'configuration':[c[0] for c in cases],'inner_MAE':loss,
                  'ensemble_member':[j in sets['Eight-model average'] for j in range(len(cases))]}).sort_values('inner_MAE').to_csv(ROOT/'full_fit.csv',index=False)
if __name__=='__main__':
    main()
