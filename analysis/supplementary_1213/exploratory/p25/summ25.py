from reviewpoint import *
from collections import Counter
e=df(prev/'local_only/events_checked.csv')
e=e[e.code.eq('P25')]
r=[];checks=[]
for w in cases:
 f,y,dt=load(w)
 g=e[e.GlobalTrialOrder==cases[w]].reset_index(drop=True)
 events=df(tables/f'events{w}.csv')
 z=events[events.frame_offset==0].reset_index(drop=True)
 p=df(tables/f'patch{w}.csv').query("method=='exclude65'")
 q=df(tables/f'qc{w}.csv')
 raw=df(tables/f'held{w}.csv').query("method=='H'")
 patches=p[p.accepted]
 ai=df(tables/'candidate_QA.csv').query('wwr==@w').reset_index(drop=True)
 assert ai.exported.eq(ai.retained).all() and (ai.exported==ai.inside_ref_rect).all()
 omitted=ai[~ai.exported]
 v=ai[ai.exported].reset_index()
 assert len(z)==len(g) and np.allclose(z.mid,v.mid)
 cuts=(v['index'].diff()>1)
 main=(g.FixationIndex.diff()==1)&(g.before==g.FixationIndex-1)&(g.ValidSceneHit)&(g.ValidSceneHit.shift(fill_value=False))&(g.tsgap<=250)
 window=main&(g.AOICategory=='Window')&(g.AOICategory.shift()!='Window')
 c=df(tables/f'visible{w}.csv')
 h=c[c.method=='H']; rot=c[c.method=='R']
 assert (h[['frac_window','frac_table','frac_equipment','full_window_screen_fraction']]>0).all().all()
 def avg(k):return np.average(h[k],weights=h.dt_s)
 def elapsed(k):return np.sum(h.dt_s*(h[k]>0))
 gap=omitted[omitted.in_video&(omitted.valid_sample_proxy>0)]
 ext=gap[gap[['d_full','d_rotation','d_prev','d_next']].min(axis=1)>0]
 robust=gap[gap[['d_full','d_rotation','d_prev','d_next']].min(axis=1)>10]
 ov=ext.dur_ms.sum()/1000
 print('gaps',w,len(ai),cuts.sum(),main.sum(),(cuts&main).sum(),window.sum(),(cuts&window).sum())
 assert not (g.start.diff().iloc[1:]<0).any()
 base_mask=boundary()
 sample=np.load(work/f'sample{w}.npz')
 for n in sample.files:
  img0=sample[n]
  b0=cv2.threshold(img0,31,1,cv2.THRESH_BINARY)[1]
  cs,_=cv2.findContours(b0,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  mask=cv2.drawContours(np.zeros_like(b0),[max(cs,key=cv2.contourArea)],0,1,-1)
  checks.append([w,int(n[1:]),iou(base_mask,mask)])
 r.append(dict(WWR=w,trial=cases[w],start=y[0,0],end=bounds(w)[1],seconds=sum(dt),frames=len(y),minInliers=q.inliers.min(),max_dt=max(dt),nExported=len(z),nAgree=z.agreement.sum(),medExportPx=z.err.median(),p95ExportPx=z.err.quantile(.95),maxExportPx=z.err.max(),prev95=events.query('frame_offset==-1').err.quantile(.95),next95=events.query('frame_offset==1').err.quantile(.95),nSample=len(sample.files),nPatchFrames=p.frame.nunique(),nPatch=len(p),nAccept=len(patches),medPatch=patches.err.median(),p95Patch=patches.err.quantile(.95),p95WindowPatch=patches[patches.region=='Window'].err.quantile(.95),sideP95=patches[(patches.u<W*.15)|(patches.u>W*.85)].err.quantile(.95),rawCandidateUnder6=(raw.err<=6).mean(),refFrameFrac=avg('in_reference'),videoWin_s=elapsed('frac_window'),videoTable_s=elapsed('frac_table'),videoEquip_s=elapsed('frac_equipment'),min_win=h.frac_window.min(),screenWinFrac=avg('full_window_screen_fraction'),altWinFrac=np.average(rot.full_window_screen_fraction,weights=rot.dt_s),outsideRefFrac=np.average(h.outside_ref_window_fraction,weights=h.dt_s*h.full_window_screen_fraction),nLong=len(ai),nOutside=len(omitted),nOnVideo=len(gap),nPotentialWin=len(ext),potentialSec=ov,nMargin10=len(robust),secMargin10=robust.dur_ms.sum()/1000,oldWindowEvents=sum(g.AOICategory=='Window'),oldWindowSeconds=g[g.AOICategory=='Window'].dur.sum()/1000,gapEdges=sum(cuts&main),gapWinEntries=sum(cuts&window)))
dump(pd.DataFrame(r),'P25_summary')
d0=pd.DataFrame(checks,columns=['WWR','frame','mask_iou'])
print(d0.groupby('WWR').mask_iou.agg(['min','median']))
dump(d0,'video_border')
print(pd.DataFrame(r).set_index('WWR').T.round(4).to_string())