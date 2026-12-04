"""Predict using a saved final ensemble and matching prepared features."""
import numpy as np
import pandas as pd
from model import pool_for

def estimate(bundle,x,im,flags,new):
    # Combine new homes with the saved references so the same similarity formula can be reused.
    ref=bundle['reference'].drop(columns=['HUD studio','HUD 1 bedroom','HUD 3 bedrooms','HUD 4+ bedrooms'],errors='ignore')
    rows=pd.concat([ref,x[ref.columns]],ignore_index=True)
    images={k:np.vstack([v,im[k]]) for k,v in bundle['images'].items()}
    # Keep the feature columns in the same order used when the ensemble was fitted.
    combined_flags=pd.concat([bundle['flags'],flags[bundle['flags'].columns]],ignore_index=True)
    features=pd.concat([bundle['new'],new[bundle['new'].columns]],ignore_index=True)
    values=[]
    # Rebuild similarities, but use only the eight configurations saved in the trained model.
    for name,_,k,_,anchor,loss in pool_for(rows,images,combined_flags.to_numpy(),features):
        if name not in bundle['states']: continue
        coef,bias=bundle['states'][name]
        # Apply saved coefficients to similarities between new homes and the training references.
        raw=bias+k[len(ref):,:len(ref)]@coef
        anchor=anchor[len(ref):]
        values.append(anchor*np.exp(raw) if loss=='log' else anchor+raw)
    assert len(values)==8
    # Convert each estimate to dollars before taking the ordinary average.
    return np.mean(values,axis=0)
