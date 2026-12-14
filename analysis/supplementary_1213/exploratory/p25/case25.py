from pathlib import Path
import cv2,numpy as np,pandas as pd,json,hashlib,sys,os
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
from common1213 import im,base,assets,df,masks,keep,loc,sha,config,correction,prose_checked
root=Path(config['out_root'])/'p25';work=root/'local_only';tables=root/'tables'
work.mkdir(parents=True,exist_ok=True);tables.mkdir(parents=True,exist_ok=True)
prev=Path(config['out_root'])/'transitions_geometry'
python02=Path(config['python02_dir'])
cv2.setNumThreads(1)
d=json.loads((python02/'local_only/index.json').read_text('utf8'))['P25']
mov=d['mov']
cases={15:5,45:1,75:3}
def scene(w):return '1-C1W'+str(w)
edges=df(python02/'QA/P25_edges.csv').set_index('trial')
def bounds(w):return edges.loc[cases[w],['start','end']].values.astype(float)
def video():return cv2.VideoCapture(mov,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,3])
def dump(a,n):a.to_csv(tables/(n+'.csv'),encoding='utf-8-sig',index=False,mode='x')
def gray(cap):return cv2.cvtColor(cap.retrieve()[1],cv2.COLOR_BGR2GRAY)
def frame(w,sec):
 c=video();c.set(0,(bounds(w)[0]+sec)*1000);c.grab();a=gray(c);c.release();return a
def ref(w):return im(assets/scene(w)/'base.png')
def stamp(c):return c.get(0)/1000
def walk(w):
 l,h=bounds(w);cap=video();cap.set(0,(l-.5)*1000)
 while cap.grab():
  t=stamp(cap)
  if t>=h-1e-5:break
  if t>=l-1e-5:yield t,gray(cap)
 cap.release()
def coded(w):
 return keep[(keep.code=='P25')&(keep.AOIImageID==scene(w))].iloc[0]
