"""Fit, verify, or score the equipment-feature ensemble from prepared input tables."""
import argparse
import joblib
from workbook_data import inputs, table
from study import HERE,OLD,inputs,pool_for,select,run,KFold,np,pd,table

def estimate(bundle,x,im,flags,new):
    ref=bundle['reference'].drop(columns=['HUD studio','HUD 1 bedroom','HUD 3 bedrooms','HUD 4+ bedrooms'],errors='ignore')
    rows=pd.concat([ref,x[ref.columns]],ignore_index=True)
    images={k:np.vstack([v,im[k]]) for k,v in bundle['images'].items()}
    combined_flags=pd.concat([bundle['flags'],flags[bundle['flags'].columns]],ignore_index=True)
    features=pd.concat([bundle['new'],new[bundle['new'].columns]],ignore_index=True)
    values=[]
    for name,_,k,_,anchor,loss in pool_for(rows,images,combined_flags.to_numpy(),features):
        if name not in bundle['states']: continue
        coef,bias=bundle['states'][name]
        raw=bias+k[len(ref):,:len(ref)]@coef
        anchor=anchor[len(ref):]
        values.append(anchor*np.exp(raw) if loss=='log' else anchor+raw)
    assert len(values)==8
    return np.mean(values,axis=0)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows')
    parser.add_argument('--images')
    parser.add_argument('--amenities')
    parser.add_argument('--features')
    args=parser.parse_args()
    paths=list(vars(args).values())
    if any(paths):
        if not all(paths): parser.error('Supply all four files together.')
        x=pd.read_csv(args.rows,index_col='Property ID',dtype={'ZIP code':str})
        im=np.load(args.images)
        assert list(x.index)==list(im['ids'])
        flags=pd.read_csv(args.amenities,index_col=0).loc[x.index]
        new=pd.read_csv(args.features,index_col=0).loc[x.index]
        print(pd.Series(estimate(joblib.load(HERE.parent/'results'/'equipment.joblib'),x,im,flags,new),index=x.index))
        return
    x,im=inputs()
    flags=table('Amenities').loc[x.index]
    new=table('Equipment and Census').loc[x.index]
    pool=[c for c in pool_for(x,im,flags.to_numpy(),new) if c[0].startswith('Equipment :: ')]
    tr=np.arange(len(x))
    y=x.rent.to_numpy()
    loss=select(pool,y,tr,KFold(3,shuffle=True,random_state=711).split(tr))
    chosen=[pool[j] for j in np.argsort(loss)[:8]]
    bundle=dict(reference=x.drop(columns='rent'),images={k:im[k] for k in ('mean','inside')},flags=flags,new=new,
                states={c[0]:run(c,y,tr,tr,True) for c in chosen})
    joblib.dump(bundle,HERE.parent/'results'/'equipment.joblib',compress=3)
    pred=estimate(joblib.load(HERE.parent/'results'/'equipment.joblib'),x.iloc[:2],{k:v[:2] for k,v in bundle['images'].items()},flags.iloc[:2],new.iloc[:2])
    direct=np.mean([run(c,y,tr,[0,1]) for c in chosen],axis=0)
    assert np.allclose(pred,direct,atol=.001)
    print('Checked saved ensemble against direct predictions')
if __name__=='__main__':
    main()
