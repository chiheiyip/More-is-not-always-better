from metrics import *
def windows(w):
 # Outside corners of the two strips in the original 8192x4096 panorama (pixel centre convention).
 topL,topR=1631,1630
 bottom,inner={15:(1732,1887),45:(1929,1987),75:(2135,2090)}[w]
 return np.array([[[4174,topL],[5467,1835],[5467,inner],[4174,bottom]],[[6825,1835],[8119,topR],[8119,bottom],[6825,inner]]],float)
def pano(w):
 x,y=windows(w).T;lon=((x+.5)/8192-.75)*(2*np.pi);lat=((y+.5)/4096-.5)*np.pi
 return np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),np.cos(lon)]).T
def polygon(normals,width,height):
 # clip full resolution viewport to the 4 angular half-planes of the side windows
 poly=np.float64([[0,0,1],[width-1,0,1],[width-1,height-1,1],[0,height-1,1]])
 for normal in normals:
  d=poly@normal
  if np.all(d>=0):continue
  if np.all(d<0):return np.zeros((0,2))
  q=[]
  for i,di in enumerate(d):
   if (di>=0)!=(d[i-1]>=0):q.append(poly[i-1]+(poly[i]-poly[i-1])*(d[i-1]/(d[i-1]-di)))
   if di>=0:q.append(poly[i])
  poly=np.array(q)
 return poly[:,:2]
def polys(w,ray,width=W,height=H):
 x=pano(w);N=np.cross(x,np.roll(x,-1,axis=1));N*=np.sign((N*x.mean(axis=1)[:,None,:]).sum(2))[:,:,None]
 return [polygon(n@ray,width,height) for n in N]
def filled(poly,shape=(H,W),scale=1):
 a=np.zeros(shape,np.uint8)
 for pts0 in poly:
  if len(pts0)>=3:cv2.fillConvexPoly(a,np.int32(np.rint((pts0+.5)/scale-.5)),1)
 return a
def run(w):
 f,y,dt=load(w);hs=y[:,3:].reshape(-1,3,3)
 rr=np.load(work/('rot%d.npy'%w));v=boundary()
 scale=4;size0=(W//scale,H//scale)
 p=cv2.resize(v,size0,interpolation=cv2.INTER_NEAREST)
 A=np.load(prev/'local_only/rays.npz')[scene(w)]
 sc=masks(scene(w));ok=sc['ValidScene']
 actual=filled(polys(w,A,ok.shape[1],ok.shape[0]),ok.shape)
 print(w,'base full projection fraction', (actual&ok).sum()/actual.sum(), 'iou with AOI', (ok&actual&sc['Window']).sum()/(ok&(actual|sc['Window'])).sum())
 # subsample reference AOI on a regular grid for fraction visible
 areas=[]
 for k in ['Window','Table','Equipment']:
  row,col=np.where((sc[k]&ok)[1::4,1::4])
  areas.append(np.float64(np.c_[col*4+1,row*4+1]))
 idx=np.cumsum([0]+list(map(len,areas)))
 grid=np.vstack(areas)
 yy,xx=np.where(p[::4,::4]);dest=np.float64(np.c_[xx*16,yy*16])
 out=[]
 def go(j):
  i,tag=j;h=(hs if tag=='H' else rr)[i]
  h=h/(h[2]@np.array([W/2,H/2,1.]));assert np.linalg.det(h)>0
  inv=np.linalg.inv(h);uv=tf(inv,grid)
  x,y2=np.rint(uv).T.astype(int)
  good=(pts(grid)@inv[2]>0)&(x>=0)&(y2>=0)&(x<W)&(y2<H)
  good[good]=v[y2[good],x[good]]
  visible=[good[k:l].mean() for k,l in zip(idx[:-1],idx[1:])]
  target=tf(h,dest);xx,yy=np.rint(target).T.astype(int)
  z=(pts(dest)@h[2]>0)&(xx>=0)&(xx<ok.shape[1])&(yy>=0)&(yy<ok.shape[0])
  z[z]=ok[yy[z],xx[z]]
  # viewport projection of full windows and intersection with reference footprint
  win=polys(w,A@h)
  big=filled(win,p.shape,scale)&p
  yi,xi=np.where(big)
  dst=np.float64(np.c_[xi*scale+1.5,yi*scale+1.5])
  if len(dst):
   xq,yq=np.rint(tf(h,dst)).T.astype(int)
   zz=(pts(dst)@h[2]>0)&(xq>=0)&(xq<ok.shape[1])&(yq>=0)&(yq<ok.shape[0])
   zz[zz]=ok[yq[zz],xq[zz]]
   missing=1-zz.mean()
  else:missing=np.nan
  return [w,i,y[i,0],dt[i],tag,z.mean(),*visible,big.sum()/p.sum(),missing]
 for t in ['H','R']:
  for i in range(len(dt)):out.append(go((i,t)))
 a=pd.DataFrame(out,columns='wwr frame time_s dt_s method in_reference frac_window frac_table frac_equipment full_window_screen_fraction outside_ref_window_fraction'.split())
 dump(a,'visible%d'%w)
 for key,b in a.groupby('method'):
  print(w,key,b.iloc[:,5:].quantile([0,.5,1]).round(3).to_string(),flush=True)
if __name__=='__main__':
 for w in map(int,sys.argv[1:]):run(w)
