from common1213 import *
from concurrent.futures import ThreadPoolExecutor
import io
cfg=json.loads((loc/'eye.json').read_text(encoding='utf8'))
m=pd.read_excel(cfg['trial_order_mapping'])
m['code']=m.Participant.map(ids)
h=df(correction/'CSV_SHA256_plan.csv').rename(columns={'trial':'GlobalTrialOrder'})
a=m.merge(h,on=keys,validate='one_to_one').merge(trials[keys+['IncludedPrimary']],on=keys,validate='one_to_one')
assert len(a)==684 and a.new.nunique()==684
T='Recording Time Stamp[ms]';F='Fixation Index';L='Fixation Duration[ms]'
def scan(x):
 blob=Path(x.CSVFile).read_bytes()
 assert hashlib.sha256(blob).hexdigest()==x.new
 if not x.IncludedPrimary:return
 v=pd.read_csv(io.BytesIO(blob),usecols=[T,F,L,'Validity Left','Validity Right','Gaze Point X[px]','Gaze Point Y[px]'])
 assert v[T].is_monotonic_increasing and v[F].dropna().is_monotonic_increasing
 valid=(v['Validity Left']==1)&(v['Validity Right']==1)&(v['Gaze Point X[px]']>=0)&(v['Gaze Point Y[px]']>=0)
 v['bad']=(~valid).cumsum()
 v['largegap']=(v[T].diff()>25).cumsum()
 seq=v.groupby(F,sort=True).agg(start=(T,'min'),end=(T,'max'),firstBad=('bad','first'),lastBad=('bad','last'),firstGap=('largegap','first'),lastGap=('largegap','last'))
 seq['tsgap']=seq.start-seq.end.shift()
 seq['invalid']=seq.firstBad-seq.lastBad.shift()
 seq['dropped']=seq.firstGap-seq.lastGap.shift()
 seq['before']=seq.index.to_series().shift()
 seq=seq.join(v[valid].groupby(F)[L].max().rename('dur')).reset_index().rename(columns={F:'FixationIndex'})
 seq['code']=x.code;seq['GlobalTrialOrder']=x.GlobalTrialOrder
 return seq
with ThreadPoolExecutor(4) as pool:
 raw=pd.concat([b for b in pool.map(scan,a.itertuples()) if b is not None],ignore_index=True)
print('hashes 684, all raw indexes',len(raw),flush=True)
raw=raw[raw.dur.notna()].copy()
write(raw,'fixation_timestamps',private)
e=pd.read_excel(loc/'02_eye_stage2/01_fixation_event_level_data.xlsx')
e['code']=e.Participant.map(ids)
e=e.merge(keep[keys+['AOIImageID']],on=keys,validate='many_to_one').drop(columns='Participant')
ix=keys+['FixationIndex']
z=e.merge(raw,on=ix,how='outer',validate='one_to_one',indicator=True)
print(z._merge.value_counts(),z.AOICategory.value_counts())
assert z._merge.eq('both').all() and z.FixationDuration.eq(z.dur).all()
z=z.sort_values(ix)
w=z[z.ValidSceneHit].groupby(keys).FixationDuration.sum()
assert len(w)==434 and np.allclose(w,keep.set_index(keys).sort_index().ValidSceneTFD)
print('valid',z.ValidSceneHit.sum(),z.tsgap.quantile([.25,.5,.9,.95,.99]).to_dict())
write(z.drop(columns='_merge'),'events_checked',private)
