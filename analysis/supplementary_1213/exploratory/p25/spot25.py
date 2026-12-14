from visible25 import *
import base64
# Approximate visible outline read off half-size 878 x 500 image strip starting at y=500, no model overlay
marks={(15,375):[(219,255),(654,256),(660,274),(221,293)],(15,450):[(289,266),(731,186),(736,225),(288,284)],
(45,900):[(0,218),(490,263),(497,311),(0,356)],(45,225):[(402,258),(836,150),(822,276),(401,307)],
(75,360):[(0,150),(494,219),(504,301),(0,389)],(75,735):[(326,220),(790,117),(800,327),(325,307)]}
def norm(h):return h/(h[2]@np.array([W/2,H/2,1.]))
def lines(a,col):
 return ''.join('<polygon points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in p)+'" fill="none" stroke="'+col+'" stroke-width="4"/>' for p in a if len(p)>=3)
def iou(a,b):return (a&b).sum()/(a|b).sum()
def spot():
 v=boundary();res=[];figs=[]
 for (w,i),small in marks.items():
  xy=np.array(small)*2+[0,500];a=np.load(work/f'sample{w}.npz')['a'+str(i)]
  f,y,dt=load(w);h=norm(y[i,3:].reshape(3,3))
  A=np.load(prev/'local_only/rays.npz')[scene(w)]
  rings=polys(w,A@h)
  check=filled([xy])&v
  est=filled(rings)&v
  sc=masks(scene(w))
  old=cv2.warpPerspective(np.uint8(sc['Window']&sc['ValidScene']),np.linalg.inv(h),(W,H),flags=cv2.INTER_NEAREST)&v
  refok=cv2.warpPerspective(np.uint8(sc['ValidScene']),np.linalg.inv(h),(W,H),flags=cv2.INTER_NEAREST)&v
  # exclude opposite wall outside selected side; other side of these six frames has no visible window
  res.append([w,i,y[i,0],len([p for p in rings if len(p)>2]),(old&check).sum()/check.sum(),(refok&check).sum()/check.sum(),iou(check,old),iou(check,est),(est.sum()*1.-check.sum())/check.sum(),check.sum()/v.sum(),est.sum()/v.sum()])
  print(w,i,np.round(res[-1][3:],4),flush=True)
  contours,_=cv2.findContours(old,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  cs=[cv2.approxPolyDP(k,2,True)[:,0] for k in contours if cv2.contourArea(k)>100]
  url=base64.b64encode(cv2.imencode('.jpg',cv2.resize(a[500:1500],(878,500),interpolation=3),[1,88])[1]).decode()
  figs.append(f'<figure><svg viewBox="0 500 1756 1000"><image href="data:image/jpeg;base64,{url}" x="0" y="500" width="1756" height="1000"/><g class="manual">{lines([xy],"#ff3150")}</g><g class="pano">{lines(rings,"#1387fc")}</g><g class="original">{lines(cs,"#009557")}</g></svg><figcaption>WWR {w}% · 第 {i} 帧 · 录像 {y[i,0]:.2f} 秒<br>底图窗区覆盖勾画窗区的 {res[-1][4]:.1%} · 全景预测与勾画 IoU {res[-1][7]:.3f}</figcaption></figure>')
 dump(pd.DataFrame(res,columns='wwr frame time_s windows recall_old reference_covered iou_old iou_full relative_area_error mark_screen_share estimate_screen_share'.split()),'side_check')
 with (work/'figs.html').open('x',encoding='utf8') as f:f.write(''.join(figs))
if __name__=='__main__':spot()
