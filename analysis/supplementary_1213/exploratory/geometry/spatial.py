from common1213 import *
from fit_geometry import feat,fit,err
arr=np.load(private/'rays.npz')
e=df(private/'events_checked.csv')
e=e[e.ValidSceneHit]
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
qa=[];results=[]
for b in [1,2]:
 for c in ['C0','C1']:
  a,t=[str(b)+'-'+c+'W'+s for s in ['15','75']]
  m,n=mask(a),mask(t)
  u,v,reg=match(a,t)
  for name,H in [('ray',np.linalg.inv(arr[t])@arr[a]),('direct',reg)]+[('fold'+str(i),np.linalg.inv(arr[t+'fold'][i])@arr[a+'fold'][i]) for i in range(5)]:
   stat=[]
   for cat in ['Table','Window','Equipment']:
    if cat not in m:stat.append(np.nan);continue
    tr=cv2.warpPerspective(m[cat].astype('uint8'),H,n[cat].shape[::-1],flags=cv2.INTER_NEAREST)>0
    stat.append((tr&n[cat]).sum()/ (tr.sum() if cat=='Window' else (tr|n[cat]).sum()))
   error=err(H,u,v)
   qa.append([a,t,name,len(u),np.median(error),np.percentile(error,90)]+stat)
   if name=='ray':print(qa[-1],flush=True)
   for k,m1,m2,mat,w in [(a,m,n,H,15),(t,n,m,np.linalg.inv(H),75)]:
    g=e[e.AOIImageID==k].copy()
    xy=g[['FixationX','FixationY']].values.astype(float)
    here=label(m1,xy)
    assert (here==g.AOICategory).all(),(k,(here!=g.AOICategory).sum())
    there=label(m2,cv2.perspectiveTransform(xy[:,None],mat)[:,0])
    small,large=(here,there) if w==15 else (there,here)
    g['part']=np.select([(small=='Window')&(large=='Window'),(large=='Window')&(small=='Background'),large=='Window',small=='Window'],['core','extension','other75','lost15'],default='outside')
    g['sec']=g.dur/1000
    z=g.groupby(keys+['part']).sec.sum().unstack('part').reindex(columns=['core','extension','other75','lost15'],fill_value=0).fillna(0)
    z['fixed75']=z.core+z.extension+z.other75
    z['observed']=z.fixed75 if w==75 else z.core+z.lost15
    z['outside_fixed75']=g.groupby(keys).sec.sum()-z.fixed75
    z['background_rest']=g.assign(sec=g.sec*((here=='Background')&(large!='Window'))).groupby(keys).sec.sum()
    z['method']=name;z['Complexity']=c;z['WWR']=w;z['Block']=b
    results.append(z.reset_index())
q=pd.DataFrame(qa,columns='from_scene to_scene method stable_pairs median_px p90_px table_iou small_window_covered equipment_iou'.split())
write(q,'S01_registration')
r=pd.concat(results,ignore_index=True)
write(r,'fixed_regions_local',private)
rows=[]
for (method,c),g in r.groupby(['method','Complexity']):
 s=g.groupby(['code','WWR']).mean(numeric_only=True).unstack('WWR').dropna()
 assert len(s)==40
 for item in ['core','extension','other75','lost15','fixed75','observed','outside_fixed75','background_rest']:
  t=s[item]
  d=t[75]-t[15]
  ci=np.percentile(rng.choice(d.values,(10000,len(d))).mean(axis=1),[2.5,97.5])
  rows.append([method,c,item,len(t),t[15].mean(),t[75].mean(),d.mean(),*ci])
z=pd.DataFrame(rows,columns='method Complexity region n seconds15 seconds75 difference low high'.split())
write(z,'S02_fixed_regions')
print(z[z.method=='ray'].round(4).to_string(index=False))