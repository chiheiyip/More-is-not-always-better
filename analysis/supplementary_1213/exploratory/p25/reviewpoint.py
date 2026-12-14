from spot25 import *
a=df(tables/'candidate_QA.csv')
ft=df(Path(d['filt'])).query("state==4").copy()
ft['mid']=(ft.timestamp+ft.duration/2)/1e6
b=a[~a.exported].merge(ft[['mid','centerX','centerY']].round({'mid':6}),how='left',on='mid') if False else pd.merge_asof(a[~a.exported].sort_values('mid'),ft[['mid','centerX','centerY']].sort_values('mid'),on='mid',tolerance=.000001,direction='nearest').sort_values(['wwr','frame']).reset_index(drop=True)
b['id']=b.index+1
assert b.centerX.notna().all()
def panel():
 rows=[]
 for w,g in b.groupby('wwr'):
  c=video();l=bounds(w)[0];c.set(0,(l-.5)*1000)
  by=g.set_index('frame');j=-1
  while c.grab():
   if stamp(c)<l-1e-5:continue
   j+=1
   if j>by.index.max():break
   if j not in by.index:continue
   a=gray(c)
   for z in by.loc[[j]].itertuples():
    x=int(round(z.centerX*W));y=int(round(z.centerY*H))
    h0=250;w0=396
    x0=max(0,min(W-w0,x-w0//2));y0=max(0,min(H-h0,y-h0//2))
    u=x-x0;v=y-y0
    patch=a[y0:y0+h0,x0:x0+w0]
    url=base64.b64encode(cv2.imencode('.jpg',cv2.resize(patch,(198,125),interpolation=3),[1,90])[1]).decode()
    rows.append([z.id,w,j,stamp(c),x,y,u,v,url])
  c.release()
 assert len(rows)==len(b)
 with (work/'review.json').open('x',encoding='utf8') as f:json.dump(rows,f)
if __name__=='__main__': panel()