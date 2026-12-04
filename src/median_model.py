"""Compare a robust median-oriented kernel model against the appearance/amenity ensemble."""
from description_kernel import inputs,extras,ROOT,SEEDS,KFold,GroupKFold,np,pd,mean_absolute_error,mean_squared_error,r2_score
from sklearn.svm import SVR
from train import predict

def cases(x,images,flags):
    base=[c for c in extras(x,images) if c[0].startswith('extended | Photo cues |')]
    out=[]
    for name,family,k,reg,anchor,loss in base:
        for w in (0,.25,1.):
            mat=k+w*(flags@flags.T)
            out.append((name+f' | text {w}',family,mat,reg,anchor,loss))
            if reg!=8.:continue
            for strength in (.05,.25,1.):
                label=f'SVR | {name} | text {w} | C {strength}'
                out.append((label,'svr',mat,strength,anchor,loss))
    return out

def run(c,y,tr,te,return_state=False):
    name,family,k,param,anchor,loss=c
    if family!='svr' and not return_state: return predict(c,y,tr,te)
    a=anchor[tr]
    target=np.log(y[tr]/a) if loss=='log' else y[tr]-a
    if family=='svr':
        scale=.24 if loss=='log' else 600.
        model=SVR(kernel='precomputed',C=param,epsilon=.08,tol=.0002).fit(k[np.ix_(tr,tr)],target/scale)
        coef=np.zeros(len(tr))
        coef[model.support_]=model.dual_coef_[0]*scale
        bias=model.intercept_[0]*scale
    else:
        from scipy.linalg import cho_factor,cho_solve
        chol=cho_factor(k[np.ix_(tr,tr)]+np.eye(len(tr))*param)
        coef,ones=cho_solve(chol,np.column_stack([target,np.ones(len(tr))])).T
        bias=coef.sum()/ones.sum()
        coef-=bias*ones
    if return_state: return coef,bias
    raw=bias+k[np.ix_(te,tr)]@coef
    return anchor[te]*np.exp(raw) if loss=='log' else anchor[te]+raw

def select(pool,y,tr,folds):
    cost=np.zeros(len(pool))
    for a,b in folds:
        for j,c in enumerate(pool):
            cost[j]+=np.abs(y[tr[b]]-run(c,y,tr[a],tr[b])).sum()/len(tr)
    return cost

def main():
    import joblib
    x,im=inputs()
    flags=pd.read_csv(ROOT/'amenities.csv',index_col='Property ID').loc[x.index]
    y=x.rent.to_numpy()
    pool=cases(x,im,flags.to_numpy())
    records=[];trials=[]
    splits=[('original',s,KFold(5,shuffle=True,random_state=s).split(x)) for s in SEEDS]
    splits+=[('additional',s,KFold(5,shuffle=True,random_state=s).split(x)) for s in (2027,731)]
    splits+=[('unseen ZIP',820,GroupKFold(5).split(x,groups=x['ZIP code']))]
    for split,seed,folds in splits:
        for f,(tr,te) in enumerate(folds,1):
            inner=(GroupKFold(3).split(tr,groups=x['ZIP code'].iloc[tr]) if split=='unseen ZIP'
                   else KFold(3,shuffle=True,random_state=seed+f).split(tr))
            cost=select(pool,y,tr,inner)
            trials.extend((split,seed,f,c[0],v) for c,v in zip(pool,cost))
            ids=np.argsort(cost)[:8]
            p=np.mean([run(pool[j],y,tr,te) for j in ids],axis=0)
            records.extend((split,seed,f,x.index[i],y[i],v) for i,v in zip(te,p))
    df=pd.DataFrame(records,columns=['split','seed','fold','property','actual','prediction'])
    df.to_csv(ROOT/'robust_predictions.csv',index=False)
    pd.DataFrame(trials,columns=['split','seed','fold','case','inner_MAE']).to_csv(ROOT/'robust_tuning.csv',index=False)
    results=[]
    for (split,seed),g in df.groupby(['split','seed']):
        assert len(g)==len(x) and g.property.is_unique
        results.append([split,seed,mean_absolute_error(g.actual,g.prediction),mean_squared_error(g.actual,g.prediction)**.5,r2_score(g.actual,g.prediction)])
    m=pd.DataFrame(results,columns=['split','seed','MAE','RMSE','R2'])
    m.to_csv(ROOT/'robust_metrics.csv',index=False)
    print(m.groupby('split')[['MAE','RMSE','R2']].mean())
    tr=np.arange(len(x))
    cost=select(pool,y,tr,KFold(3,shuffle=True,random_state=711).split(tr))
    for tag,eligible in [('robust',np.arange(len(pool))),('amenities',np.array([j for j,c in enumerate(pool) if c[1]!='svr']))]:
        js=eligible[np.argsort(cost[eligible])[:8]]
        states={pool[j][0]:run(pool[j],y,tr,tr,True) for j in js}
        joblib.dump(dict(reference=x.drop(columns='rent'),images={k:im[k] for k in ('mean','inside')},flags=flags,states=states),ROOT/(tag+'_model.joblib'),compress=3)
if __name__=='__main__':
    main()
