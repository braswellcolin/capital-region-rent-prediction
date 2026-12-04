"""Compare prompt and parcel features; validate the fitted ensemble at property and ZIP levels."""
from train import ROOT,SEEDS,build_cases,features,predict,inner_weights,KFold,np,pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import GroupKFold

def extras(x,images):
    basic,loc,comp,photo,*_,anchors=features(x,images)
    look=x.filter(like='visual_').to_numpy()/.06
    cues=look@look.T/look.shape[1]
    # A two-family assessment may cover the entire building. Keep value features for class 210 only.
    valid=x.parcel_class.eq(210)&x.parcel_value.gt(0)
    ratio=(np.log(x.parcel_value)-x.ZHVI).clip(-1.6,1.6).where(valid,0).to_numpy()
    whole=valid.astype(float).to_numpy()
    parcel=3*np.outer(ratio,ratio)+.25*np.outer(whole,whole)
    prior=anchors['size & market']*np.exp(.25*ratio)
    variants={'Photo cues':cues,'Assessment':parcel,'Both':cues+parcel}
    new=[]
    for mode,extra in variants.items():
        k=basic+1.5*loc+1.2*comp+.65*loc*comp+2*photo+extra
        for anchor,offset in [('flat',anchors['flat']),('size',anchors['size & market']),('parcel',prior)]:
            if anchor=='parcel' and mode=='Photo cues': continue
            for reg in (2.,8.,24.):
                for loss in ('log','dollars'):
                    label=f'extended | {mode} | {anchor} | {reg} | {loss}'
                    new.append((label,'kernel',k,reg,offset,loss))
    return new

def inputs():
    x=pd.read_csv(ROOT/'study_rows.csv',index_col='Property ID',dtype={'ZIP code':str})
    x=x.join(pd.read_csv(ROOT/'assessed.csv',index_col='Property ID')).join(pd.read_csv(ROOT/'appearance.csv',index_col='Property ID'))
    im=np.load(ROOT/'image_vectors.npz')
    assert list(x.index)==list(im['ids'])
    return x,im

def main():
    x,images=inputs()
    cases=build_cases(x,images)+extras(x,images)
    y=x.rent.to_numpy()
    records=[]; tuning=[]
    splits=[('original',s,KFold(5,shuffle=True,random_state=s).split(x)) for s in SEEDS]
    splits+=[('additional',s,KFold(5,shuffle=True,random_state=s).split(x)) for s in (2027,731)]
    splits.append(('unseen ZIP',820,GroupKFold(5).split(x,groups=x['ZIP code'])))
    for split,seed,folds in splits:
        for f,(tr,te) in enumerate(folds,1):
            if split=='unseen ZIP':
                # Keep ZIPs apart in the inner and outer loops of this stress test.
                losses=np.zeros(len(cases))
                for a,b in GroupKFold(3).split(tr,groups=x['ZIP code'].iloc[tr]):
                    for j,c in enumerate(cases):
                        losses[j]+=np.abs(y[tr[b]]-predict(c,y,tr[a],tr[b])).sum()/len(tr)
            else:
                losses,_=inner_weights(cases,y,tr,seed+f)
            rank=np.argsort(losses)
            methods={'Expanded ensemble':rank[:8],
                     'Earlier ensemble':[j for j in rank if not cases[j][0].startswith('extended')][:8]}
            for variant in ('Photo cues','Assessment','Both'):
                methods[variant]=[j for j in rank if cases[j][0].startswith('extended | '+variant+' |')][:8]
            tuning.extend([split,seed,f,c[0],v] for c,v in zip(cases,losses))
            for name,js in methods.items():
                p=np.mean([predict(cases[j],y,tr,te) for j in js],axis=0)
                records.extend([split,seed,f,x.index[i],name,y[i],val] for i,val in zip(te,p))
    df=pd.DataFrame(records,columns=['split','seed','fold','property','method','actual','prediction'])
    df.to_csv(ROOT/'extended_predictions.csv',index=False)
    pd.DataFrame(tuning,columns=['split','seed','fold','configuration','inner_MAE']).to_csv(ROOT/'extended_tuning.csv',index=False)
    stats=[]
    for (split,seed,name),g in df.groupby(['split','seed','method']):
        assert g.property.is_unique and len(g)==len(x)
        stats.append([split,seed,name,mean_absolute_error(g.actual,g.prediction),mean_squared_error(g.actual,g.prediction)**.5,r2_score(g.actual,g.prediction)])
    m=pd.DataFrame(stats,columns=['split','seed','method','MAE','RMSE','R2'])
    m.to_csv(ROOT/'extended_metrics.csv',index=False)
    print(m.groupby(['split','method'])[['MAE','RMSE','R2']].mean().round(2))
    loss,_=inner_weights(cases,y,np.arange(len(y)),711)
    ids=np.argsort(loss)[:8]
    pd.DataFrame({'configuration':[cases[j][0] for j in ids],'inner_MAE':loss[ids]}).to_csv(ROOT/'ensemble.csv',index=False)
if __name__=='__main__':
    main()
