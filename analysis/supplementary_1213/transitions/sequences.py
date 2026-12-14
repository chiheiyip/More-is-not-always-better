from common1213 import *
e=df(private/'events_checked.csv').sort_values(keys+['FixationIndex']).reset_index(drop=True)
e['ww']=e.WWR.str[-2:].astype(int)
sc=['Background','Table','Equipment','Window']
by=keys+['Complexity','ww','Block']
seq=e.groupby(keys)
prev=seq.AOICategory.shift()
nexta=e.AOICategory
adj=seq.FixationIndex.diff().eq(1)&e.before.eq(e.FixationIndex-1)&nexta.isin(sc)&prev.isin(sc)
e['source']=prev
e['target']=nexta
e['WindowEvent']=nexta.eq('Window')
e['windowSeconds']=e.dur.where(e.WindowEvent,0)/1000.
base=keep[keys+['Complexity','WWR','Block']].copy()
base['ww']=base.pop('WWR').str[-2:].astype(int)
base=base.set_index(by)
def gettrial(rule,allowed):
 keepedge=adj&allowed
 src=prev.where(keepedge,'Unknown')
 z=e[by].copy()
 z['edges']=keepedge.astype(int)
 z['entries']=(keepedge&prev.ne('Window')&e.WindowEvent).astype(int)
 z['unk_window']=(~keepedge&e.WindowEvent).astype(int)
 z['window_events']=e.WindowEvent.astype(int)
 z['from_window']=(keepedge&prev.eq('Window')).astype(int)
 # An uninterrupted window bout is assigned to the visible preceding AOI only when the first edge is eligible
 run=~(keepedge&prev.eq('Window')&e.WindowEvent)
 e['boutid']=run.cumsum()
 startprev=src.where(run).ffill()
 assert not ((startprev=='Window')&e.WindowEvent).any()
 z['timed_window']=e.windowSeconds
 for a in sc[:-1]+['Unknown']:
  z[a+'_entries']=(src.eq(a)&e.WindowEvent).astype(int)
  z[a+'_time']=e.windowSeconds.where(startprev.eq(a),0.)
  if a!='Unknown':
   z[a+'_total']=src.eq(a).astype(int)
   z[a+'_exit']=(src.eq(a)&~nexta.eq(a)).astype(int)
   z[a+'_reverse']=(src.eq('Window')&nexta.eq(a)).astype(int)
 z=z.groupby(by).sum().reindex(base.index)
 assert len(z)==434 and z.notna().all().all()
 assert np.allclose(z.timed_window,z.filter(regex='_time$').sum(axis=1))
 z['rule']=rule
 e2=e[keepedge]
 counts=e2.groupby(['Complexity','ww','source','target']).size().reset_index(name='N')
 counts['rule']=rule
 return z.reset_index(),counts
rules={'gap250':e.tsgap.le(250),'gap100':e.tsgap.le(100),'gap500':e.tsgap.le(500),'index_only':e.tsgap.notna(),'strict':(e.tsgap.le(250)&e.invalid.eq(0)&e.dropped.eq(0))}
allz=[];allc=[]
for k,x in rules.items():
 q,c=gettrial(k,x);allz.append(q);allc.append(c)
full=pd.concat(allz,ignore_index=True);counts=pd.concat(allc,ignore_index=True)
write(full,'T01_trial_level');write(counts,'T02_transition_matrix')
print(full.groupby('rule')[['edges','entries','unk_window','window_events']].sum())
for name in ['gap250','strict']:
 d=full[full.rule==name]
 print(d.groupby(['Complexity','ww'])[['entries','Background_entries','Table_entries','Equipment_entries','Unknown_entries']].sum().to_string())
