"""Download supplementary sources and rebuild frozen CLIP features on the CPU."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import zipfile
import numpy as np
import pandas as pd
import onnxruntime as ort
from scipy.special import softmax
from clip_encoder import weights, tokens, unit, pixels, ROOMS, PAIRS

ROOT=Path(__file__).resolve().parents[1]

# Each tuple names an appearance comparison, its room weighting, and two opposing descriptions.
PROMPTS = [('staging', 'all', 'a professionally staged furnished home', 'an empty unfurnished rental'), ('setting', 'outside', 'a secluded house surrounded by woods', 'a house on a busy city street'), ('style', 'outside', 'a large custom built home', 'a simple small bungalow'), ('view', 'outside', 'a lake or mountain view from a house', 'houses and a street outside the window'), ('yard', 'outside', 'a landscaped garden with a deck', 'a paved parking area'), ('counter', 'kitchen', 'a kitchen with a stone countertop and island', 'a kitchen with laminate countertops'), ('appliances', 'kitchen', 'a renovated kitchen with stainless steel appliances', 'a dated kitchen with white appliances'), ('bath', 'bathroom', 'a bathroom with a glass walk in shower and tile', 'a basic bathroom with a plastic tub surround'), ('bedroom', 'bedroom', 'a spacious furnished bedroom with large windows', 'a small basic bedroom'), ('flooring', 'inside', 'wide plank wood flooring', 'worn carpet or vinyl flooring'), ('light', 'inside', 'a bright airy room with large windows', 'a dim room with small windows'), ('construction', 'inside', 'custom millwork and high ceilings', 'plain walls and low ceilings'), ('finish', 'inside', 'luxury finishes and designer fixtures', 'basic inexpensive rental finishes')]

def source_folder():
    # Reuse local source files first; download only when the required sources are missing.
    data=ROOT/'data'
    if (data/'photos').is_dir() and (data/'clip_weights').is_dir():
        return data
    downloaded=data/'downloaded'
    if (downloaded/'complete.txt').exists():
        return downloaded/'data'
    # Read the public Drive link and expected checksum from the small repository configuration file.
    config=json.loads((data/'download.json').read_text())
    archive=data/'downloaded'/'sources.zip'
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        if not config['url']:
            raise RuntimeError('The Google Drive link has not been set in data/download.json yet.')
        import gdown
        print('Downloading supplementary data from Google Drive...',flush=True)
        # Keep incomplete downloads separate; accept the ZIP only after its checksum matches.
        partial=archive.with_suffix('.partial')
        result=gdown.download(url=config['url'],output=str(partial),quiet=False,fuzzy=True,use_cookies=False)
        if not result:
            raise RuntimeError('Download failed. Check that the file is shared with anyone with the link.')
        verify(partial,config['sha256'])
        partial.replace(archive)
    verify(archive,config['sha256'])
    print('Extracting supplementary data...',flush=True)
    destination=archive.parent.resolve()
    with zipfile.ZipFile(archive) as z:
        # Reject archive paths that escape the download folder or attempt to create symbolic links.
        for item in z.infolist():
            target=(destination/item.filename).resolve()
            if not target.is_relative_to(destination) or (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Unsafe archive entry')
        z.extractall(destination)
    base=destination/'data'
    if not (base/'photos').is_dir() or not (base/'clip_weights').is_dir():
        raise ValueError('The archive is missing photos or CLIP weights.')
    # Mark extraction complete only after the required source folders are present.
    (destination/'complete.txt').write_text(config['sha256'])
    return base

def verify(path,expected):
    # Hash the archive in chunks instead of loading the entire ZIP into memory.
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            digest.update(chunk)
    if digest.hexdigest()!=expected:
        raise ValueError('Supplementary archive checksum mismatch. Download the original ZIP again.')

def rebuild(out):
    base=source_folder()
    # Load the frozen pretrained text and image encoders; this step does not train CLIP.
    cfg=json.loads(weights(base/'clip_weights','tokenizer.json').read_text(encoding='utf8'))['model']
    tokenizer=cfg['vocab'],{tuple(p.split()):i for i,p in enumerate(cfg['merges'])}
    opts=ort.SessionOptions(); opts.intra_op_num_threads=4
    def session(kind):
        return ort.InferenceSession(str(weights(base/'clip_weights','onnx/'+kind+'_model_quantized.onnx')),opts,providers=['CPUExecutionProvider'])
    language=session('text'); visual=session('vision')
    def vector(phrase):
        return unit(language.run(None,{'input_ids':tokens(phrase,tokenizer)})[0])[0]
    # Encode room descriptions and appearance comparisons into the same space as the image vectors.
    phrases=['a real estate photo of a '+r for r in ROOMS]+[p for pair in PAIRS for p in pair]
    text=np.stack([vector(p) for p in phrases])
    directions=np.stack([vector(a)-vector(b) for _,_,a,b in PROMPTS])
    homes=pd.read_csv(ROOT/'data'/'listing_text.csv')['Property ID'].to_numpy(str)
    # Select only photos belonging to the final cohort and keep a reproducible numeric filename order.
    files=sorted((p for p in (base/'photos').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png') and p.stem.split('_')[0] in homes), key=lambda p:tuple(map(int,re.match(r'prop([0-9]+)_([0-9]+)',p.stem).groups())))
    keys=np.array([re.match(r'(prop[0-9]+_[0-9]+)',p.stem).group(1) for p in files])
    if len(set(keys))!=len(keys): raise ValueError('Duplicate photo IDs')
    batches=[]
    print(f'Processing {len(files)} photos with pretrained CLIP on the CPU...',flush=True)
    from itertools import groupby
    done=0; next_progress=0
    # Quantized inference depends on batch composition. Match the original per-property batches.
    for _,items in groupby(files,key=lambda p:p.stem.split('_')[0]):
        home=list(items)
        for i in range(0,len(home),8):
            batch=home[i:i+8]
            batches.append(unit(visual.run(None,{'pixel_values':np.stack([pixels(p) for p in batch])})[0]))
            done+=len(batch)
            if done>=next_progress or done==len(files):
                print(f'  CLIP photos: {done}/{len(files)}',flush=True)
                next_progress=done+240
    # Compare every photo with all phrases, then convert room similarities to relative weights.
    emb=np.vstack(batches); sim=emb@text.T
    rooms=softmax(100*sim[:,:9],axis=1)
    contrast=sim[:,9::2]-sim[:,10::2]
    raw=emb@directions.T
    groups=np.array([k.split('_')[0] for k in keys])
    homes=pd.read_csv(ROOT/'data'/'listing_text.csv')['Property ID'].to_numpy(str)
    mean=[]; inside=[]; semantic=[]; appearance=[]
    # Room scores control which photos contribute most to each appearance comparison.
    by_type={'all':np.ones(len(raw)),'inside':rooms[:,:4].sum(1),'outside':rooms[:,4:6].sum(1),
             'kitchen':rooms[:,0],'bathroom':rooms[:,1],'bedroom':rooms[:,3]}
    # Pool photos per property; one average observation softens scores when a room is rarely shown.
    for home in homes:
        mask=groups==home
        if not mask.any(): raise ValueError('Missing photos for '+home)
        e=emb[mask]; r=rooms[mask]; c=contrast[mask]; avg=c.mean(0)
        mean.append(e.mean(0)); inside.append(np.average(e,axis=0,weights=.1+r[:,:4].sum(1)))
        semantic.append(np.r_[avg,((r[:,:6]*c[:,:6]).sum(0)+avg[:6])/(1+r[:,:6].sum(0)),r.mean(0)])
        appearance.append([(raw[mask,j].mean()+by_type[kind][mask]@raw[mask,j])/(1+by_type[kind][mask].sum()) for j,(_,kind,_,_) in enumerate(PROMPTS)])
    # Save new property summaries for the rent model and per-photo scores for the report figures.
    np.savez_compressed(out/'rebuilt_photo_features.npz',ids=homes,mean=mean,inside=inside,semantic=semantic,appearance=appearance)
    rebuilt=out/'clip'; rebuilt.mkdir(exist_ok=True)
    np.savez_compressed(rebuilt/'per_photo.npz',keys=keys,emb=emb,similarity=sim)
    np.savez_compressed(rebuilt/'prompt_vectors.npz',directions=directions,names=[p[0] for p in PROMPTS])
    for name in ('room_labels.csv',): shutil.copyfile(ROOT/'data'/'clip'/name,rebuilt/name)
    report=dict(processed_photos=len(files),modeling_photos=int(np.isin(groups,homes).sum()),modeling_homes=len(homes),encoder='frozen CLIP ViT-B/32 quantized ONNX',device='CPU')
    (out/'clip_processing.json').write_text(json.dumps(report,indent=2))
    return out/'rebuilt_photo_features.npz'
