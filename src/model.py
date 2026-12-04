"""Final kernel construction, ridge fitting and inner-validation selection."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from sklearn.model_selection import KFold

def features(x,images):
    def matrix(*cols):
        return np.column_stack(cols)
    # Scale size and market values against fixed references so their magnitudes are comparable.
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
    # Combine numerical similarities with exact matches for categorical listing details.
    flags=x.filter(like=' mention').to_numpy(dtype=float)
    basic=linear(matrix(a/.4,beds/1.3,baths/.9,v/.5,h/.4,hb/.45,r/.4))
    for col,weight in [('Garage',.4),('Cooling type',.55),('Heating type',.25),('ZIP code',.25)]:
        c=x[col].to_numpy().astype(str)
        basic+=weight*(c[:,None]==c[None,:])
    basic+=.45*linear(flags)
    # Nearby homes and homes with similar sizes and local markets receive higher similarities.
    loc=np.exp(-geo/24)
    comparable=np.exp(-.5*(size_dist/1.5)**2-.5*(market_dist/1.7)**2)
    # Use both equally averaged and interior weighted photo vectors to compare appearances.
    pooled=(cosine(images['mean'])+cosine(images['inside']))/2
    appearance=np.exp(-5*(1-pooled))
    semantic=linear(x[[f'clip_{i}' for i in range(9)]].to_numpy()/.09)/9
    photo=semantic+appearance
    visual_distance=np.maximum(0,1-pooled)
    # Starting rents are either fixed or calculated from size, beds, baths and home values.
    anchors={'flat':np.full(len(x),2600.),
             'size & market':2600*np.exp(.5*a+.32*v+.06*beds+.09*baths),
             'HUD bedrooms':1.35*x.hud_beds.to_numpy()*np.exp(.32*a+.22*v)}
    return basic,loc,comparable,photo,geo,size_dist,market_dist,visual_distance,{k:np.asarray(v) for k,v in anchors.items()}

def predict(case,y,tr,te):
    _,family,k,reg,anchor,loss=case
    # Learn a correction to the starting rent, either as a log ratio or a dollar difference.
    target=np.log(y[tr]/anchor[tr]) if loss=='log' else y[tr]-anchor[tr]
    cross=k[np.ix_(te,tr)]
    gram=k[np.ix_(tr,tr)]
    # Add the ridge penalty to the training kernel and solve for weights and an intercept.
    chol=cho_factor(gram+np.eye(len(tr))*reg,check_finite=False)
    coef,unit=cho_solve(chol,np.column_stack([target,np.ones(len(tr))]),check_finite=False).T
    offset=coef.sum()/unit.sum()
    residual=offset+cross@(coef-offset*unit)
    # Apply the learned correction and return predictions in dollars.
    return anchor[te]*np.exp(residual) if loss=='log' else anchor[te]+residual

def pool_for(x,images,flags,equipment):
    """Exactly the 24 candidate settings used by the final ensemble."""
    basic,loc,comp,photo,*_,anchors=features(x,images)
    look=x.filter(like='visual_').to_numpy()/.06
    cues=look@look.T/look.shape[1]
    # Add listing, location, market and photo similarity components with fixed feature weights.
    kernel=basic+1.5*loc+1.2*comp+.65*loc*comp+2*photo+cues
    equipment_values=equipment.to_numpy()
    contents=equipment_values@equipment_values.T
    pool=[]
    # Compare 2 starting methods, 3 penalties, 2 adjustment types and 2 text weights: 24 candidates.
    for anchor,offset in [('flat',anchors['flat']),('size',anchors['size & market'])]:
        for alpha in (2.,8.,24.):
            for loss in ('log','dollars'):
                for weight in (.25,1.):
                    name=f'Equipment :: extended | Photo cues | {anchor} | {alpha} | {loss} | text {weight}'
                    pool.append((name,'kernel',kernel+weight*(flags@flags.T)+contents*.5,alpha,offset,loss))
    return pool

def run(case,y,train,test,return_state=False):
    if not return_state:
        return predict(case,y,train,test)
    # Save coefficients and intercept so the final ensemble can predict without fitting again.
    _,_,kernel,alpha,anchor,loss=case
    target=np.log(y[train]/anchor[train]) if loss=='log' else y[train]-anchor[train]
    chol=cho_factor(kernel[np.ix_(train,train)]+np.eye(len(train))*alpha)
    coef,ones=cho_solve(chol,np.column_stack([target,np.ones(len(train))])).T
    bias=coef.sum()/ones.sum()
    return coef-bias*ones,bias

def select(pool,y,train,folds):
    # Score candidates only on inner validation homes; lower average absolute error is better.
    costs=np.zeros(len(pool))
    for a,b in folds:
        for j,case in enumerate(pool):
            costs[j]+=np.abs(y[train[b]]-run(case,y,train[a],train[b])).sum()/len(train)
    return costs
