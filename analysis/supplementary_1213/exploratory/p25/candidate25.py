from spot25 import *
cfg=json.loads((loc/'eye.json').read_text(encoding='utf8'))
paths=pd.read_excel(cfg['trial_order_mapping'])
ft=df(Path(d['filt'])).query("state==4").copy()
ft['mid']=(ft.timestamp+ft.duration/2)/1e6
b0=boundary()
raw=pd.read_csv(d['raw'],usecols=['timestamp','leftGazePoint.gazeBitMask','rightGazePoint.gazeBitMask','gazePoint.point.x','gazePoint.point.y'])
valid=((raw['leftGazePoint.gazeBitMask']&8)>0)&((raw['rightGazePoint.gazeBitMask']&8)>0)&(raw['gazePoint.point.x']>=0)&(raw['gazePoint.point.y']>=0)
rows=[];checks=[]
for w in cases:
 f,y,dt=load(w);hs=y[:,3:].reshape(-1,3,3);rs=np.load(work/f'rot{w}.npy')
 A=np.load(prev/'local_only/rays.npz')[scene(w)]
 k=coded(w)
 p=Path(paths[(paths.Participant==k.Participant)&(paths.GlobalTrialOrder==cases[w])].CSVFile.item())
 q=pd.read_csv(p,low_memory=False)
 z=q.groupby('Fixation Index')['Recording Time Stamp[ms]'].min()
 existing=df(tables/f'events{w}.csv').query('frame_offset==0')
 checkm=df(correction/'CSV_SHA256_plan.csv')
 assert sha(p)==checkm[(checkm.code=='P25')&(checkm.trial==cases[w])].new.item()
 print(w,'export',len(z),'kept',len(existing),'times',z.min(),z.max(),flush=True)
 checks.append([w,sha(p),sha(assets/scene(w)/'base.png'),len(z),len(existing),sha(next((base/'顺序1').glob(f'{cases[w]} C1 W{w} *.jpg')))])
 times0=ft.timestamp.values/1e3
 exported=set(np.argmin(abs(times0[:,None]-z.values[None,:]),axis=0))
 sc=masks(scene(w))['ValidScene']
 a=ft.reset_index(drop=True)
 t=a.mid.between(existing.mid.min()-1e-6,existing.mid.max()+1e-6)
 for e in a[t].itertuples():
  x,yc=e.centerX*W,e.centerY*H
  ins=0<=x<W and 0<=yc<H and bool(b0[int(yc),int(x)])
  i=np.searchsorted(y[:,0],e.mid)
  fit=norm(hs[i])
  pt=tf(fit,np.array([[x,yc]]))[0]
  xin,yin=np.floor(pt).astype(int)
  onref=0<=xin<sc.shape[1] and 0<=yin<sc.shape[0] and (fit[2]@[x,yc,1]>0)
  hits=[]
  for hh in [fit,norm(rs[i]),norm(hs[i-1]),norm(hs[i+1])]:
   hits.append(max([cv2.pointPolygonTest(np.float32(poly),(x,yc),True) for poly in polys(w,A@hh) if len(poly)>=3],default=-10000))
  si=slice(*np.searchsorted(raw.timestamp.values,[e.timestamp,e.timestamp+e.duration]))
  rows.append([w,i,e.mid,e.duration/1000,e.Index in exported,existing.mid.sub(e.mid).abs().min()<1e-6,valid[si].sum(),ins,onref,onref and sc[yin,xin],*hits])
a=pd.DataFrame(rows,columns='wwr frame mid dur_ms exported retained valid_sample_proxy in_video inside_ref_rect in_valid_ref d_full d_rotation d_prev d_next'.split())
dump(a,'candidate_QA')
print(a.groupby(['wwr','exported','in_valid_ref']).size())
print(a.query('not exported and in_video and valid_sample_proxy>0').groupby('wwr').agg({'dur_ms':['size','sum'],'d_full':lambda x:(x>0).sum()}))
print(a.query('not exported and in_video and valid_sample_proxy>0 and d_full>10 and d_prev>10 and d_next>10 and d_rotation>10').groupby('wwr').dur_ms.agg(['size','sum']))
dump(pd.DataFrame(checks,columns='wwr csv_sha256 image_sha256 exported retained panorama_sha256'.split()),'sources')
