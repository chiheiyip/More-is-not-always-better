from pathlib import Path
import sys,json,hashlib,re,subprocess
import numpy as np,pandas as pd,cv2
from collections import Counter
cv2.setNumThreads(2)
import os
# Locations come from the JSON named by $SUPP1213_CONFIG (configs/supplementary_1213.example.json).
config=json.loads(Path(os.environ['SUPP1213_CONFIG']).read_text(encoding='utf-8'))
base=Path(config['data_root'])                    # panoramas in base/'顺序1'
correction=Path(config['correction_dir'])
loc=Path(config['run_local'])
rv=loc/'revision_run'
out=Path(config['out_root'])/'transitions_geometry'
data=out/'tables'; private=out/'local_only'
data.mkdir(parents=True,exist_ok=True); private.mkdir(parents=True,exist_ok=True)
assets=Path(config['package_dir'])/'Step02_AOI_Audit/Assets'
def df(p):return pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip',low_memory=False)
def tab(k):return df(next(rv.rglob(k+'_*.csv')))
def write(a,n,where=data):a.to_csv(where/(n+'.csv'),encoding='utf-8-sig',index=False)
def im(p):return cv2.imdecode(np.fromfile(p,np.uint8),0)
def masks(k):
 a={f.stem[5:]:im(f)>0 for f in (assets/k).glob('mask_*.png')}
 v=a['ValidScene'];a['Background']=v&~(a['Window']|a['Table']|a.get('Equipment',False))
 return a
ids=df(Path(config['code_map'])).set_index('OriginalCode').PackageCode.to_dict()
from prose_guard import prose_checked  # noqa: E402,F401 - re-exported for the report scripts
trials=df(loc/'02_eye_stage2/eye_stage2_model_input.csv')
trials['code']=trials.Participant.map(ids)
keep=trials[trials.IncludedPrimary].copy()
keys=['code','GlobalTrialOrder']
assert len(keep)==434 and keep.code.nunique()==47
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
