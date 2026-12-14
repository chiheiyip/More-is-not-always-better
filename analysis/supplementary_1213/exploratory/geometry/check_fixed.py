from common1213 import *
from scipy.stats import t as student
from scipy.stats import false_discovery_control
rng=np.random.default_rng(8635)
def test(d):
 a=d.to_numpy()
 stat=d.mean()
 sims=rng.integers(0,2,(50000,len(a)),dtype=np.int8)*2-1
 p=((np.abs((sims*a).mean(axis=1))>=abs(stat)-1e-12).sum()+1)/50001
 h=d.sem()*student.ppf(.975,len(d)-1)
 return [len(d),stat,stat-h,stat+h,p]
def holm(p):
 p=p.to_numpy()
 x=np.argsort(p)
 a=np.minimum(1,np.maximum.accumulate(p[x]*np.arange(len(p),0,-1)))
 return a[np.argsort(x)]
z=df(private/'fixed_links_local.csv').query("method=='ray' and rule=='gap250'")
e=df(private/'events_checked.csv')
e=e[e.ValidSceneHit].copy()
e['WWR']=e.WWR.str[-2:].astype(int)
e=e[e.WWR.isin([15,75])]
def label(k,xy):
 m=masks(k);i,j=np.floor(xy).astype(int).T
 h,w=m['Window'].shape
 ok=(i>=0)&(j>=0)&(i<w)&(j<h)
 t=np.zeros(len(i),dtype=bool)
 t[ok]=(m['ValidScene']&m['Table'])[j[ok],i[ok]]
 return t
arr=np.load(private/'rays.npz')
e['orig']=e.dur.where(e.AOICategory.eq('Table'),0)/1000
for k,g in e.groupby('AOIImageID'):
 mat=np.linalg.inv(arr[k[:-2]+'15'])@arr[k]
 xy=cv2.perspectiveTransform(g[['FixationX','FixationY']].to_numpy(dtype=float)[:,None],mat)[:,0]
 e.loc[g.index,'small']=g.dur.where(label(k[:-2]+'15',xy),0)/1000
z=z.merge(e.groupby(keys)[['small','orig']].sum(),on=keys,validate='one_to_one')
rows=[]
for c,g in z.groupby('Complexity'):
 m=g.groupby(['code','WWR']).mean(numeric_only=True)
 for cat in ['Background','Table']+(['Equipment'] if c=='C1' else []):
  m[cat+'_pct']=100*m[cat+'_in']/m[cat+'_opp'].replace(0,np.nan)
  m[cat+'_balance']=m[cat+'_in']-m[cat+'_out']
 for item in m:
  f=item.split('_')[-1]
  if item in ['orig','small']:f='table_anchor'
  if f not in ['seconds','in','out','balance','pct','table_anchor'] or item.startswith('unmapped') or m[item].isna().all():continue
  t=m[item].unstack('WWR').dropna()
  rows.append([c,item,f,*test(t[75]-t[15])])
q=pd.DataFrame(rows,columns='Complexity item family pairs difference t_low t_high p_flip'.split())
q['p_holm']=q.groupby('family').p_flip.transform(holm)
q.loc[q.family=='table_anchor','p_holm']=np.nan
write(q,'S04_fixed_tests')
print(q.round(4).to_string(index=False))
