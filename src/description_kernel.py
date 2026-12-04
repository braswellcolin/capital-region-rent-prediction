"""Test additional description similarity using a price-free home and amenity vocabulary."""
import re
from pathlib import Path
from extended import ROOT,inputs,extras
from train import KFold,np,pd,SEEDS,predict
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import GroupKFold

CONCEPTS=[
    'waterfront|lakefront|riverfront|lake access','seasonal|winter rental|temporary','furnished',
    'utilities included|heat included|all inclusive','pet friendly|pets allowed','student housing|college students',
    'condo|apartment|duplex|townhouse','cottage|bungalow|cabin','ranch','farmhouse|farm house',
    'victorian|colonial|historic','mid century|contemporary|modern','luxury|luxurious|upscale',
    'new construction|newly built|brand new','renovated|remodeled|updated','open concept|open floor',
    'fireplace|wood stove','vaulted ceilings|high ceilings|cathedral ceilings','hardwood',
    'stainless steel','granite|quartz|marble','dishwasher','washer|laundry','finished basement',
    'office|work from home','ensuite|en suite|primary suite','porch|patio|deck','fenced',
    'acre|acres|acreage','wooded|woods|secluded','mountain views|lake views','downtown|walkable',
    'off street|driveway','garage','pool','hot tub','carriage house|in law','private entrance']
def main():
    from source_text import source_text
    x,im=inputs()
    texts=source_text()
    flags=np.array([[float(bool(re.search(r'\b(?:'+term+r')\b',texts.get(i,''),re.I))) for term in CONCEPTS] for i in x.index])
    pd.DataFrame(flags,index=x.index,columns=CONCEPTS).to_csv(ROOT/'amenities.csv')
    test_amenities(x,im,flags)

def test_amenities(x,im,flags):
    y=x.rent.to_numpy()
    old=[c for c in extras(x,im) if c[0].startswith('extended | Photo cues |')]
    variants=[]
    for w in (0,.25,1.):
        for name,fam,k,reg,anc,loss in old:
            variants.append((name+f' | text {w}',fam,k+w*(flags@flags.T),reg,anc,loss))
    stats=[]; records=[]; tuning=[]
    splits=[('original',s,KFold(5,shuffle=True,random_state=s).split(x)) for s in SEEDS]
    splits+=[('additional',s,KFold(5,shuffle=True,random_state=s).split(x)) for s in (2027,731)]
    splits+=[('unseen ZIP',820,GroupKFold(5).split(x,groups=x['ZIP code']))]
    for split,seed,folds in splits:
        for f,(tr,te) in enumerate(folds,1):
            inner=(GroupKFold(3).split(tr,groups=x['ZIP code'].iloc[tr]) if split=='unseen ZIP'
                   else KFold(3,shuffle=True,random_state=seed+f).split(tr))
            cost=np.zeros(len(variants))
            for a,b in inner:
                for j,c in enumerate(variants):
                    cost[j]+=np.abs(y[tr[b]]-predict(c,y,tr[a],tr[b])).sum()/len(tr)
            tuning.extend([split,seed,f,c[0],v] for c,v in zip(variants,cost))
            ids=np.argsort(cost)[:8]
            p=np.mean([predict(variants[j],y,tr,te) for j in ids],axis=0)
            records.extend([split,seed,f,x.index[i],y[i],v] for i,v in zip(te,p))
    df=pd.DataFrame(records,columns=['split','seed','fold','property','actual','prediction'])
    df.to_csv(ROOT/'amenity_predictions.csv',index=False)
    pd.DataFrame(tuning,columns=['split','seed','fold','configuration','inner_MAE']).to_csv(ROOT/'amenity_tuning.csv',index=False)
    for (split,seed),g in df.groupby(['split','seed']):
        assert len(g)==len(x) and g.property.is_unique
        stats.append([split,seed,mean_absolute_error(g.actual,g.prediction),mean_squared_error(g.actual,g.prediction)**.5,r2_score(g.actual,g.prediction)])
    m=pd.DataFrame(stats,columns=['split','seed','MAE','RMSE','R2'])
    m.to_csv(ROOT/'amenity_metrics.csv',index=False)
    print(m.groupby('split')[['MAE','RMSE','R2']].mean())
if __name__=='__main__':
    import sys
    if '--prepared' in sys.argv:
        x,im=inputs()
        flags=pd.read_csv(ROOT/'amenities.csv',index_col='Property ID').loc[x.index]
        test_amenities(x,im,flags.to_numpy())
    else:
        main()
