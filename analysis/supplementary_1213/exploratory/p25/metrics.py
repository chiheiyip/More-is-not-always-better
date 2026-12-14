from fit25 import *
import struct
def source():
 with open(mov,'rb') as f:
  f.seek(-1000000,2);m=f.read()
 assert m.find(b'ctts')<0 and struct.unpack_from('>I',m,m.find(b'mdhd')+16)[0]==90000
 assert struct.unpack_from('>i',m,m.find(b'elst')+16)[0]==0
 j=m.find(b'stts')+8;n=struct.unpack_from('>I',m,j)[0]
 p=np.frombuffer(m,dtype='>u4',offset=j+4,count=n*2).reshape(-1,2)
 return np.r_[0,np.cumsum(np.repeat(p[:,1],p[:,0].astype(int)))/90000]
def load(w):
 f=np.load(work/('feat%d.npz'%w));y=f['y'];times=source()
 l,h=bounds(w)
 assert np.allclose(y[:,0],times[(times>=l-1e-5)&(times<h-1e-5)],atol=.00001,rtol=0)
 return f,y,np.diff(np.r_[y[:,0],h])
def pts(a):return np.c_[a,np.ones(len(a))]
def K(w):
 h,b=ref(w).shape
 return np.array([[820,0,914],[0,820,1028],[0,0,1.]]),np.array([[820*W/b,0,914*W/b],[0,820*H/h,1028*H/h],[0,0,1.]])
def rigid(b,h,k):
 kr,kv=k
 inl=np.linalg.norm(tf(h,b[:,:2])-b[:,2:],axis=1)<6
 def ray(x,k):
  p=pts(x)@np.linalg.inv(k).T;return p/np.linalg.norm(p,axis=1)[:,None]
 u,v=ray(b[inl,:2],kv),ray(b[inl,2:],kr)
 if len(u)<5:return h
 U,S,V=np.linalg.svd(v.T@u)
 return kr@U@np.diag([1,1,np.linalg.det(U@V)])@V@np.linalg.inv(kv)
def boundary():
 a=np.load(work/'sample15.npz')
 # use the fixed black border mask, fill holes from black objects inside
 def one(s):
  mask=(s>=32).astype('uint8')
  cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  return cv2.drawContours(np.zeros_like(mask),[max(cs,key=cv2.contourArea)],0,1,-1)
 return (np.mean([one(a[n]) for n in a.files[::7]],axis=0)>=.5).astype(np.uint8)
def cv(w):
 f,y,dt=load(w)
 k=K(w);v=boundary();sc=masks(scene(w));wref=ref(w).shape[1]
 a=np.load(work/('sample%d.npz'%w));out=[];hold=[];rr=[]
 for i,row in enumerate(y):
  t,n,s=row[:3];h=row[3:].reshape(3,3);b=f['m'+str(i)]
  r=rigid(b,h,k);rr.append(r)
  p=b[:,:2];q=b[:,2:]
  ef=np.linalg.norm(tf(h,p)-q,axis=1)
  er=np.linalg.norm(tf(r,p)-q,axis=1)
  valid=(ef<6)
  pts0=tf(h,np.array([[W/2,H/2]]))[0]
  out.append([w,i,t,dt[i],n,s,*pts0,np.median(ef[valid]),np.median(er[valid]),np.percentile(er[valid],95)])
  if i%15:continue
  # independent spatial holdout cells; no inlier filter on test pairs
  groups=((q[:,0]//160)+2*(q[:,1]//160)).astype(int)%4
  for j in range(4):
   tr=groups!=j
   if tr.sum()<8 or tr.all():continue
   hh,m=cv2.findHomography(p[tr],q[tr],cv2.RANSAC,6)
   if hh is None:continue
   ro=rigid(b[tr],hh,k)
   for idd in [hh,ro]:
    e=np.linalg.norm(tf(idd,p[~tr])-q[~tr],axis=1)
    for u,kq,dd in zip(p[~tr],q[~tr],e):
     x1,y1=np.int32(kq);z='Window' if sc['Window'][y1,x1] else 'Table' if sc['Table'][y1,x1] else 'Other'
     hold.append([w,i,j,'H' if idd is hh else 'R',*u,*kq,z,min(u[0],W-u[0])<.15*W,dd])
 e=pd.DataFrame(hold,columns='wwr frame fold method u v x y AOI side15 err'.split())
 dump(e,'held%d'%w)
 a=pd.DataFrame(out,columns='wwr frame t_s dt_s candidates inliers center_x center_y fit_med rot_med rot95'.split())
 dump(a,'qc%d'%w)
 np.save(work/('rot%d.npy'%w),np.array(rr))
 print(w,a[['center_x','center_y','fit_med','rot_med','rot95']].quantile([0,.5,.95,1]).round(2),flush=True)
 print(e.groupby(['method','AOI']).err.agg(['size','median',lambda x:(x<=6).mean()]).round(2),flush=True)
if __name__=='__main__':
 for w in map(int,sys.argv[1:]):cv(w)
