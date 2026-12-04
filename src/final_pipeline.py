"""Train and evaluate ONLY the selected eight-member Equipment + CLIP family."""
from pathlib import Path
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from model import pool_for, select, run
from workbook_data import inputs, table

# Repeat the outer splits reproducibly using these five fixed random seeds.
SEEDS=(42,127,309,2027,731)

def prepare():
    x, images=inputs()
    assert len(x)==150 and x.index.is_unique
    # Align every prepared feature table to the same property ID order.
    flags=table('Amenities').loc[x.index]
    equipment=table('Equipment').loc[x.index]
    pool=[c for c in pool_for(x,images,flags.to_numpy(),equipment)
          if c[0].startswith('Equipment :: ')]
    return x,images,flags,equipment,pool

def predict_eight(pool,y,tr,te,seed):
    # Choose the eight lowest inner-validation errors without using the outer test rents.
    costs=select(pool,y,tr,KFold(3,shuffle=True,random_state=seed).split(tr))
    chosen=np.argsort(costs)[:8]
    individual=np.array([run(pool[j],y,tr,te) for j in chosen]).T
    return individual,chosen,costs

def evaluate(out):
    x,images,flags,equipment,pool=prepare(); y=x.rent.to_numpy()
    rows=[]; trials=[]; individual_rows=[]
    # Outer validation repeats five folds; each fold trains on 120 homes and tests on 30.
    for repeat, seed in enumerate(SEEDS, 1):
        for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(x),1):
            estimates,chosen,costs=predict_eight(pool,y,tr,te,seed+fold)
            # Fit the square footage benchmark using exactly the same training and test homes.
            baseline=make_pipeline(SimpleImputer(strategy='median'),LinearRegression()).fit(x[['Area (sq ft)']].iloc[tr],y[tr]).predict(x[['Area (sq ft)']].iloc[te])
            for k,i in enumerate(te):
                rows.extend([(seed,fold,x.index[i],'Final model',y[i],estimates[k].mean()),
                             (seed,fold,x.index[i],'Area-only linear regression',y[i],baseline[k])])
                for rank,j in enumerate(chosen):
                    individual_rows.append((seed,fold,x.index[i],rank+1,pool[j][0],y[i],estimates[k,rank]))
            trials.extend((seed,fold,c[0],v) for c,v in zip(pool,costs))
        print(f'  Evaluation repeat {repeat} of 5 complete',flush=True)
    # Save held-out predictions, individual model estimates and the tuning record for inspection.
    predictions=pd.DataFrame(rows,columns=['seed','fold','property','method','actual','prediction'])
    predictions.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(individual_rows,columns=['seed','fold','property','model_rank','configuration','actual','prediction']).to_csv(out/'individual_predictions.csv',index=False)
    pd.DataFrame(trials,columns=['seed','fold','configuration','inner_MAE']).to_csv(out/'tuning.csv',index=False)
    scores=[]
    # Compute metrics over all 150 held-out predictions in each repeat, then average repeats.
    for (seed,method),g in predictions.groupby(['seed','method']):
        assert len(g)==150 and g.property.is_unique
        scores.append((seed,method,mean_absolute_error(g.actual,g.prediction),mean_squared_error(g.actual,g.prediction)**.5,r2_score(g.actual,g.prediction)))
    metrics=pd.DataFrame(scores,columns=['seed','method','MAE','RMSE','R2'])
    metrics.to_csv(out/'repeat_metrics.csv',index=False)
    summary=metrics.groupby('method')[['MAE','RMSE','R2']].mean()
    summary.to_csv(out/'summary_metrics.csv')
    # After evaluation, select settings again and fit the deployable ensemble using all 150 homes.
    tr=np.arange(len(x)); costs=select(pool,y,tr,KFold(3,shuffle=True,random_state=711).split(tr))
    chosen=np.argsort(costs)[:8]
    pd.DataFrame({'configuration':[c[0] for c in pool],'inner_MAE':costs,'selected':[i in chosen for i in range(len(pool))]}).to_csv(out/'full_fit_settings.csv',index=False)
    bundle=dict(reference=x.drop(columns='rent'),images={k:images[k] for k in ('mean','inside')},flags=flags,new=equipment,
                states={pool[j][0]:run(pool[j],y,tr,tr,True) for j in chosen})
    joblib.dump(bundle,out/'equipment.joblib',compress=3)
    print(f"  Final model MAE: ${summary.loc['Final model','MAE']:.2f} per month",flush=True)
    return x,pool

def learning_curve(out,x,pool):
    """Retune every small subset; keep the same outer test properties at all sizes."""
    y=x.rent.to_numpy(); rows=[]
    # With one training home, use fixed settings because three inner folds are impossible.
    fixed_settings=[('flat',2.,.25),('flat',8.,.25),('flat',8.,1.),('flat',24.,1.),
                    ('size',2.,.25),('size',8.,.25),('size',8.,1.),('size',24.,1.)]
    fixed=[next(c for c in pool if c[0]==f'Equipment :: extended | Photo cues | {a} | {r} | log | text {w}') for a,r,w in fixed_settings]
    for repeat, seed in enumerate(SEEDS, 1):
        for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(x),1):
            for size in (1,5,20,40,60,80,100):
                for draw in range(10):
                    # Draw a reproducible smaller subset from the outer training homes, never the test homes.
                    rng=np.random.default_rng(np.random.SeedSequence([711,seed,fold,draw]))
                    small=np.sort(rng.choice(tr,size,replace=False))
                    if size==1: pred=np.mean([run(c,y,small,te) for c in fixed],axis=0)
                    else: pred=predict_eight(pool,y,small,te,seed+fold)[0].mean(axis=1)
                    rows.extend((seed,fold,draw,size,x.index[i],y[i],v) for i,v in zip(te,pred))
        print(f'  Training size repeat {repeat} of 5 complete',flush=True)
    frame=pd.DataFrame(rows,columns=['seed','fold','draw','training_homes','property','actual','prediction'])
    # Reuse this run's full-size predictions for the 120-home point on the learning curve.
    saved=pd.read_csv(out/'predictions.csv'); saved=saved[saved.method.eq('Final model')]
    frame=pd.concat([frame,saved.drop(columns='method').assign(draw=0,training_homes=120)],ignore_index=True)
    frame['absolute_error']=(frame.prediction-frame.actual).abs()
    frame.to_csv(out/'learning_curve_predictions.csv',index=False)
    frame.groupby(['seed','training_homes']).absolute_error.mean().unstack().to_csv(out/'learning_curve_repeat_mae.csv')

def predict_prepared(bundle_path,rows,images,amenities,features):
    """Predict from compatible prepared inputs; never unpickle untrusted model files."""
    from equipment_model import estimate
    bundle=joblib.load(bundle_path)
    x=pd.read_csv(rows,index_col='Property ID',dtype={'ZIP code':str})
    im=np.load(images)
    assert list(x.index)==list(im['ids'])
    return pd.Series(estimate(bundle,x,im,pd.read_csv(amenities,index_col=0).loc[x.index],
                              pd.read_csv(features,index_col=0).loc[x.index]),index=x.index,name='Predicted rent')
