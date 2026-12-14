from metrics import *
from scipy.spatial import cKDTree
def template(w):
 y0=ref(w);sc=masks(scene(w))
 v=boundary()
 f,y,dt=load(w)
 imgs=np.load(work/('sample%d.npz'%w))
 an=[];qa=[]
 # select corners in the physically labelled AOIs independent of transform
 for z in ['Window','Table','Equipment']:
  m=(sc[z]&sc['ValidScene']).astype('uint8')
  valid=cv2.erode(sc['ValidScene'].astype('uint8'),np.ones((65,65),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
  m=cv2.dilate(m,np.ones((15,15),'uint8'))&valid
  corner=cv2.goodFeaturesToTrack(y0,60,.005,55,mask=m,blockSize=7)
  for x1,y1 in np.rint(corner[:,0]).astype(int):an.append((x1,y1,z))
 grid=np.array([z[:2] for z in an])
 for i,row in enumerate(y):
  if i%15:continue
  a=imgs['a'+str(i)]
  h=row[3:].reshape(3,3)
  # place small independent search patches in rectified reference coordinates
  b=f['m'+str(i)]
  far=cKDTree(grid).query(b[:,2:])[0]>65
  ex=None
  if far.sum()>=10:
   ex,m=cv2.findHomography(b[far,:2],b[far,2:],cv2.RANSAC,6)
   if m is not None and m.sum()<10:ex=None
  for k,hh in [('all',h),('exclude65',ex)]:
   if hh is None: continue
   hh=hh/(hh[2]@np.array([W/2,H/2,1.]));inv=np.linalg.inv(hh)
   uv=tf(inv,grid)
   # rule out rays behind the view
   good=(pts(grid)@inv[2])>0
   img=cv2.warpPerspective(a,hh,y0.shape[::-1],flags=cv2.INTER_LINEAR)
   cover=cv2.warpPerspective(v,hh,y0.shape[::-1],flags=cv2.INTER_NEAREST)
   for (x1,y1,z),(u1,v1),ok in zip(an,uv,good):
    if not ok or not (0<=u1<W and 0<=v1<H):continue
    cover1=cover[y1-30:y1+31,x1-30:x1+31]
    if not cover1.all():continue
    cut=img[y1-30:y1+31,x1-30:x1+31];target=y0[y1-18:y1+19,x1-18:x1+19]
    s=cv2.matchTemplate(cut,target,cv2.TM_CCOEFF_NORMED)
    _,peak,_,(u,l)=cv2.minMaxLoc(s)
    def off(p,q,r):return .5*(p-r)/(p-2*q+r) if p+r<2*q else 0
    x=u-12;y2=l-12
    if 0<u<24 and 0<l<24:
     x+=off(*s[l,u-1:u+2].astype(float));y2+=off(*s[l-1:l+2,u].astype(float))
    qa.append([w,i,k,z,x1,y1,u1,v1,peak,x,y2,np.hypot(x,y2),peak>=.8 and 0<u<24 and 0<l<24])
 a=pd.DataFrame(qa,columns='wwr frame method region x y u v ncc dx dy err accepted'.split())
 dump(a,'patch%d'%w)
 print(w,a.groupby(['method','region']).accepted.agg(['size','mean']).round(3))
 print(a[a.accepted].groupby(['method','region']).err.quantile([.5,.95]).unstack().round(2),flush=True)
def check(w):
 f,y,dt=load(w);H0=y[:,3:].reshape(-1,3,3)
 g=df(prev/'local_only/events_checked.csv')
 g=g[(g.code=='P25')&(g.GlobalTrialOrder==cases[w])].copy()
 a=df(Path(d['filt'])).query("state==4")
 g=pd.merge_asof(g.sort_values('start').assign(us=lambda v:v.start*1000),a[['timestamp','duration','centerX','centerY']],left_on='us',right_on='timestamp',direction='nearest')
 g['offset_ms']=(g.us-g.timestamp)/1000
 g['durDiff']=abs(g.dur-g.duration/1000)
 g['mid']=(g.timestamp+g.duration/2)/1e6
 print(w,len(g),g.offset_ms.abs().describe()[['50%','max']].tolist(),g.durDiff.max(),g.timestamp.nunique())
 sc=masks(scene(w));rows=[]
 for z in g.itertuples():
  i=np.searchsorted(y[:,0],z.mid)
  for j in [-1,0,1]:
   if not 0<=i+j<len(y):continue
   p=tf(H0[i+j],np.array([[z.centerX*W,z.centerY*H]]))[0];x1,y1=np.floor(p).astype(int)
   cat='OffStimulus'
   if 0<=x1<sc['ValidScene'].shape[1] and 0<=y1<sc['ValidScene'].shape[0] and sc['ValidScene'][y1,x1]:
    cat=next(c for c in ['Window','Table','Equipment','Background'] if sc[c][y1,x1])
   rows.append([w,z.FixationIndex,z.mid,z.offset_ms,z.durDiff,z.dur,i+j,j,z.FixationX,z.FixationY,*p,np.linalg.norm(p-[z.FixationX,z.FixationY]),z.AOICategory,cat,cat==z.AOICategory])
 a=pd.DataFrame(rows,columns='wwr fixation mid offset_ms dur_diff_ms duration frame frame_offset x y recx recy err original predicted agreement'.split())
 dump(a,'events%d'%w)
 print(a.groupby('frame_offset').err.quantile([.5,.95]).unstack().round(2),a.groupby('frame_offset').agreement.mean(),flush=True)
if __name__=='__main__':
 for w in map(int,sys.argv[1:]):
  if not (tables/('qc%d.csv'%w)).exists():cv(w)
  # events%d.csv: check() is the one verify25.py ran (identical code); its landmark output was a draft.
  check(w);template(w)
