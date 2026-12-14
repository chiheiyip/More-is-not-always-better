from common1213 import *
import itertools
cv2.setRNGSeed(1213)
w,h,f=1540,1660,645.
sx,sy=np.meshgrid((np.arange(w)-(w-1)/2)/f,(np.arange(h)-(h-1)/2)/f)
lon=np.arctan(sx);lat=np.arctan2(sy,np.hypot(1,sx))
mx=np.float32((lon/(2*np.pi)+.75)*8192-.5);my=np.float32((.5+lat/np.pi)*4096-.5)
K=np.array([[f,0,(w-1)/2],[0,f,(h-1)/2],[0,0,1.]])
def feat(a):
 kp,d=cv2.SIFT_create(nfeatures=9500,contrastThreshold=.014).detectAndCompute(a,None)
 return np.float32([v.pt for v in kp]),d
def fit(a,b):return cv2.findHomography(a,b,cv2.RANSAC,3.,maxIters=10000,confidence=.999)[0]
def err(m,a,b):return np.linalg.norm(cv2.perspectiveTransform(a[:,None],m)[:,0]-b,axis=1)
def find(k,p):
 a=im(p);assert a.shape==(4096,8192)
 b=im(assets/k/'base.png')
 rect=cv2.remap(a,mx,my,cv2.INTER_LINEAR)
 u,du=feat(rect);v,dv=feat(b)
 match=cv2.FlannBasedMatcher(dict(algorithm=1,trees=6),dict(checks=96)).knnMatch(du,dv,k=2)
 pairs=[(m.queryIdx,m.trainIdx,m.distance/n.distance) for m,n in match if m.distance<.73*n.distance]
 pairs=pd.DataFrame(pairs,columns=['i','j','r']).sort_values('r').drop_duplicates('j')
 i,j=pairs.i.values,pairs.j.values
 u,v=u[i],v[j]
 ids=np.unique(np.round(v/4),axis=0,return_index=True)[1]
 u,v=u[ids],v[ids]
 # Hold out disjoint spatial cells, without using fit inlier labels to define test points.
 group=(np.floor(v[:,0]/130)+3*np.floor(v[:,1]/130)).astype(int)%5
 angle=np.column_stack([np.arctan((u[:,0]-(w-1)/2)/f),np.arctan2(u[:,1]-(h-1)/2,np.hypot(f,u[:,0]-(w-1)/2))])*8192/(2*np.pi)
 errs=np.zeros((len(u),2));folds=[]
 for j in range(5):
  tr=group!=j
  for idx,uu in enumerate([u,angle]):
   H=fit(uu[tr],v[tr]);errs[~tr,idx]=err(H,uu[~tr],v[~tr])
   if idx==0:folds.append(H)
 H=fit(u,v); mask=err(H,u,v)<3.
 H=cv2.findHomography(u[mask],v[mask],0)[0]
 mat=np.linalg.inv(H@K)
 center=cv2.RQDecomp3x3(H@K)[1];center/=center[2,2]
 cov=cv2.contourArea(cv2.convexHull(v[mask]))/b.size
 return [k,p.name,len(u),int(mask.sum()),np.sum(errs[:,0]<=3),np.sum(errs[:,1]<=3),np.median(errs[:,0]),np.median(errs[:,1]),cov,center[0,0],center[1,1],center[0,2],center[1,2],center[0,1]],mat,folds,v[mask]
def scene(p):
 name=p.stem.split()
 return ('1-' if name[0].isnumeric() else '2-')+name[1]+name[2]
def run():
 rows=[];arr={}
 for p in sorted((base/'顺序1').glob('* W*.jpg')):
  k=scene(p)
  row,A,F,v=find(k,p)
  rows.append(row)
  print(k,len(v),[round(float(s),2) for s in row[4:]],flush=True)
  arr[k]=A;arr[k+'fold']=np.array([np.linalg.inv(H@K) for H in F]);arr[k+'hits']=v
 assert {r[0] for r in rows}==set(keep.AOIImageID)
 write(pd.DataFrame(rows,columns='scene panorama matches inliers cv_perspective_3px cv_erp_flat_3px median_perspective_px median_erp_flat_px hull_fraction fx fy cx cy skew'.split()),'G01_geometry_validation')
 np.savez(private/'rays.npz',**arr)
if __name__=='__main__':run()