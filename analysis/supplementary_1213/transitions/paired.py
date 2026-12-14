from common1213 import *
from scipy.stats import false_discovery_control
t=df(data/'T01_trial_level.csv')
rng=np.random.default_rng(1213)
def ci(x):
 x=np.array(x);x=x[np.isfinite(x)]
 if len(x)==0:return (np.nan,)*2
 return np.percentile(x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1),[2.5,97.5])
def pval(x):
 x=x.dropna().values
 if not len(x):return np.nan
 y=(2*rng.integers(0,2,(50000,len(x)),dtype=np.int8)-1)*x
 return (1+(np.abs(y.mean(1))>=abs(np.mean(x))-1e-12).sum())/50001
def holm(x):
 x=x.copy();m=len(x);ii=np.argsort(x);x[ii]=np.minimum(1,np.maximum.accumulate(x[ii]*np.arange(m,0,-1)));return x
rows=[];means=[];tot=[];summ=[]
for rule,d in t.groupby('rule'):
 for c,g in d.groupby('Complexity'):
  sources=['Background','Table']+(['Equipment'] if c=='C1' else [])
  for w,z in g.groupby('ww'):
   for s in sources:
    a=z.sum(numeric_only=True);n=a[s+'_entries']
    tot.append([rule,c,w,s,len(z),z.code.nunique(),a.entries,n,n/a.entries,a[s+'_total'],n/a[s+'_total'],a[s+'_exit'],n/a[s+'_exit'],a[s+'_reverse'],a[s+'_time'],a.timed_window,a.Unknown_time,a.Unknown_entries])
  for layer,g0 in [('all',g),('round1',g[g.Block==1]),('round2',g[g.Block==2])]:
   if rule!='gap250' and layer!='all':continue
   dg=g0.groupby(['code','ww'])
   m=dg.sum(numeric_only=True)
   for s in sources+['Unknown','All']:
    if s in sources:
     metrics={'entries_per_trial':dg[s+'_entries'].mean(),'per100links':100*m[s+'_entries']/m.edges,'next_window_pct':100*m[s+'_entries']/m[s+'_total'].replace(0,np.nan),'pct_exits_to_window':100*m[s+'_entries']/m[s+'_exit'].replace(0,np.nan),'window_seconds_per_trial':dg[s+'_time'].mean(),'reverse_per_trial':dg[s+'_reverse'].mean()}
    elif s=='Unknown':metrics={'window_seconds_per_trial':dg.Unknown_time.mean()}
    else:metrics={'window_seconds_per_trial':dg.timed_window.mean(),'entries_per_trial':dg.entries.mean()}
    for k,series in metrics.items():
     a=series.unstack('ww')
     use=a.dropna(subset=[15,75]);diff=use[75]-use[15]
     if not len(diff):continue
     p=pval(diff) if layer=='all' and rule=='gap250' and s in sources and k in ['entries_per_trial','next_window_pct','per100links'] else np.nan
     rows.append([rule,layer,c,s,k,len(diff),use[15].mean(),use[75].mean(),diff.mean(),*ci(diff),p,(diff>1e-10).sum(),(diff< -1e-10).sum()])
     if layer=='all':
      for w in [15,45,75]:means.append([rule,c,s,k,w,a[w].count(),a[w].mean()])
   if rule=='gap250' and layer=='all':
    for s in sources:
     for w in [15,45,75]:
      mm=m.xs(w,level='ww')
      n=mm[s+'_entries'];b=mm.entries
      f=n/b.replace(0,np.nan)
      summ.append([c,w,s,f.count(),f.mean(),*ci(f)])
a=pd.DataFrame(rows,columns='rule layer Complexity source metric pairs WWR15 WWR75 diff ci_low ci_high p_sign_flip increased decreased'.split())
for k in ['entries_per_trial','next_window_pct','per100links']:
 ix=(a.metric==k)&a.p_sign_flip.notna()
 assert ix.sum()==5
 a.loc[ix,'p_Holm_5']=holm(a.loc[ix,'p_sign_flip'].values)
write(a,'T03_paired_W75_minus_W15')
write(pd.DataFrame(tot,columns='rule Complexity WWR source trials participants total_entries n_from_source fraction_from_source opportunities next_window_rate exits exit_to_window_rate reverse_n attributed_seconds window_seconds unknown_seconds unknown_n'.split()),'T04_pooled_by_condition')
write(pd.DataFrame(means,columns='rule Complexity source metric WWR participants mean'.split()),'T05_participant_means')
write(pd.DataFrame(summ,columns='Complexity WWR source n_with_entry mean_source_share ci_low ci_high'.split()),'T06_source_by_participant')
print(a[(a.rule=='gap250')&(a.layer=='all')&a.metric.isin(['entries_per_trial','next_window_pct','window_seconds_per_trial'])].iloc[:,[2,3,4,5,6,7,8,9,10,14]].round(4).to_string(index=False))