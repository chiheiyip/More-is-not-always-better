from case25 import *
import time,threading
edges.loc[5,'start']=753.3333333333334
W,H=1756,2072
size=(800,944)
def features(a):
 s=cv2.resize(a,size,interpolation=cv2.INTER_AREA)
 kp,D=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.014).detectAndCompute(s,None)
 x=np.float32([k.pt for k in kp]).reshape(-1,2)
 return (x+.5)*[a.shape[1]/size[0],a.shape[0]/size[1]]-.5,D
def tf(H,x):return cv2.perspectiveTransform(np.float64(x)[:,None],H)[:,0]
def matches(pair):
 t,a=pair
 p,desc=features(a)
 C=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=50)).knnMatch(desc,D,k=2)
 good=sorted([(m.distance/n.distance,m.queryIdx,m.trainIdx) for m,n in C if m.distance<.73*n.distance])
 chosen=set();pairs=[]
 for _,i,j in good:
  key=tuple((q[j]/7).round())
  if key in chosen: continue
  chosen.add(key);pairs.append(np.r_[p[i],q[j]])
 b=np.array(pairs).reshape(-1,4)
 hh=None
 if len(b)>6:
  hh,_=cv2.findHomography(b[:,:2],b[:,2:],cv2.RANSAC,6,maxIters=2000,confidence=.999)
 if hh is None:hh=np.full((3,3),np.nan)
 z=np.linalg.norm(tf(hh,b[:,:2])-b[:,2:],axis=1) if len(b) else np.zeros(0)
 good=z<=6
 if good.sum()>=8:
  hh=cv2.findHomography(b[good,:2],b[good,2:],0)[0]
 return t,len(b),good.sum(),hh,b
def run(w):
 global q,D
 q,D=features(ref(w))
 samples={};rows=[];data={};batch=[]
 with ThreadPoolExecutor(6) as pool:
  def collect():
   for t,n,m,h,b in pool.map(matches,batch):
    data['m'+str(len(rows))]=np.float32(b)
    rows.append([t,n,m,*h.ravel()])
   batch.clear()
  for i,(t,a) in enumerate(walk(w)):
   if i%15==0:samples['a'+str(i)]=a
   batch.append((t,a))
   if len(batch)==24:collect()
  collect()
 y=np.array(rows)
 np.savez(work/('feat%d.npz'%w),y=y,**data)
 np.savez(work/('sample%d.npz'%w),**samples)
 print(w,len(rows),y[0,0],y[-1,0],np.percentile(y[:,2],[0,1,5,50,99]),time.time()-start,flush=True)
if __name__=='__main__':
 start=time.time()
 for w in cases:run(w)
