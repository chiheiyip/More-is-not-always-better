from common1213 import *
from fit_geometry import feat,fit,err
arr=np.load(private/'rays.npz')
e=df(private/'events_checked.csv')
e=e.sort_values(keys+['FixationIndex'])
def mask(k):
 m=masks(k)
 for z in m:m[z]&=m['ValidScene']
 return m
def match(a,b):
 u,d=feat(im(assets/a/'base.png'));v,g=feat(im(assets/b/'base.png'))
 mm=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=96)).knnMatch(d,g,k=2)
 x,y=zip(*[(p.queryIdx,p.trainIdx) for p,q in mm if p.distance<.70*q.distance])
 u,v=u[list(x)],v[list(y)]
 H=fit(u,v)
 ok=err(H,u,v)<3
 return u[ok],v[ok],cv2.findHomography(u[ok],v[ok],0)[0]
def label(m,xy):
 i,j=np.floor(xy).astype(int).T
 z=np.full(len(i),'outside',dtype=object)
 h,w=m['Window'].shape
 ok=(i>=0)&(j>=0)&(i<w)&(j<h)
 for k in ['Background','Table','Window','Equipment']:
  if k in m:z[np.flatnonzero(ok)[m[k][j[ok],i[ok]]]]=k
 return z
rng=np.random.default_rng(1213)

results=[]
for b in [1,2]:
 for c in ['C0','C1']:
  a,t=[str(b)+'-'+c+'W'+s for s in ['15','75']]
  n=mask(t)
  u,v,reg=match(a,t)
  for name,H in [('ray',np.linalg.inv(arr[t])@arr[a]),('direct',reg)]+[('fold'+str(i),np.linalg.inv(arr[t+'fold'][i])@arr[a+'fold'][i]) for i in range(5)]:
   for k,w in [(a,15),(t,75)]:
    g=e[e.AOIImageID==k].copy()
    xy=g[['FixationX','FixationY']].values.astype(float)
    if w==15:xy=cv2.perspectiveTransform(xy[:,None],H)[:,0]
    g['target']=np.where(g.ValidSceneHit,label(n,xy),'outside')
    if w==75:assert (g[g.ValidSceneHit].target==g[g.ValidSceneHit].AOICategory).all()
    seq=g.groupby(keys)
    prev=seq.target.shift()
    adj=seq.FixationIndex.diff().eq(1)&g.before.eq(g.FixationIndex-1)&g.target.ne('outside')&prev.ne('outside')
    for rule,allow in [('gap250',g.tsgap.le(250)),('strict',g.tsgap.le(250)&g.invalid.eq(0)&g.dropped.eq(0)),('gap100',g.tsgap.le(100)),('gap500',g.tsgap.le(500)),('index_only',g.tsgap.notna())]:
     if name!='ray' and rule!='gap250':continue
     z=g[keys].copy()
     for cat in ['Background','Window','Table']+(['Equipment'] if c=='C1' else []):
      z[cat+'_seconds']=g.dur.where(g.target==cat,0)/1000
      if cat=='Window':continue
      z[cat+'_in']=(adj&allow&prev.eq(cat)&g.target.eq('Window')).astype(int)
      z[cat+'_out']=(adj&allow&prev.eq('Window')&g.target.eq(cat)).astype(int)
      z[cat+'_opp']=(adj&allow&prev.eq(cat)).astype(int)
     z['unmapped_seconds']=g.dur.where(g.ValidSceneHit&g.target.eq('outside'),0)/1000
     z=z.groupby(keys).sum()
     z['method']=name;z['Complexity']=c;z['WWR']=w;z['rule']=rule
     results.append(z.reset_index())
r=pd.concat(results,ignore_index=True)
write(r,'fixed_links_local',private)
rows=[]
for (method,rule,c),g in r.groupby(['method','rule','Complexity']):
 m=g.groupby(['code','WWR']).mean(numeric_only=True).dropna(axis=1,how='all')
 for cat in ['Background','Table']+(['Equipment'] if c=='C1' else []):
  m[cat+'_pct']=100*m[cat+'_in']/m[cat+'_opp'].replace(0,np.nan)
  m[cat+'_balance']=m[cat+'_in']-m[cat+'_out']
 for item in m:
  if item=='GlobalTrialOrder':continue
  t=m[item].unstack('WWR').dropna()
  d=t[75]-t[15]
  ci=np.percentile(rng.choice(d.values,(10000,len(d))).mean(axis=1),[2.5,97.5])
  rows.append([method,rule,c,item,len(t),t[15].mean(),t[75].mean(),d.mean(),*ci])
z=pd.DataFrame(rows,columns='method rule Complexity item n mean15 mean75 difference low high'.split())
write(z,'S03_fixed_links')
print(z.query("method=='ray' and rule=='gap250'").round(4).to_string(index=False))