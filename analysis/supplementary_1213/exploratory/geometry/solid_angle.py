from common1213 import *
arr=np.load(private/'rays.npz')
geo=df(data/'G01_geometry_validation.csv').set_index('scene')
r11=tab('R11')
def omega(A,X,Y):
 p=[a*X+b*Y+c for a,b,c in A]
 return abs(np.linalg.det(A)) / (p[0]**2+p[1]**2+p[2]**2)**1.5
def solid(a,b,c):
 return 2*np.arctan2(abs(np.linalg.det([a,b,c])),1+a@b+b@c+a@c)
def Kinv(w,h,fx,fy,dx,dy):
 return np.linalg.inv([[fx,0,dx],[0,fy,dy],[0,0,1.]])
rows=[];qc=[]
for k,r in geo.iterrows():
 m=masks(k);v=m['ValidScene'];h,w=v.shape
 for cat in list(m):
  m[cat]=m[cat]&v
  if cat!='ValidScene':
   t=r11[(r11.AOIImageID==k)&(r11.AOICategory==cat)]
   assert t.PixelArea.iloc[0]==m[cat].sum()
 A=arr[k]
 hull=cv2.convexHull(np.int32(arr[k+'hits'].round()))
 hit=cv2.fillConvexPoly(np.zeros(v.shape,np.uint8),hull,1)>0
 x,y=np.arange(w)[None,:],np.arange(h)[:,None]
 wgt=omega(A,x,y)
 vec=[A@np.array([a,b,1]) for a,b in [(-.5,-.5),(w-.5,-.5),(w-.5,h-.5),(-.5,h-.5)]]
 vec=[z/np.linalg.norm(z) for z in vec]
 sr=solid(*vec[:3])+solid(vec[0],vec[2],vec[3])
 assert abs(wgt.sum()-sr)<1e-5
 qc.append([k,sr,wgt.sum(),wgt[v].sum(),(hit&v).sum()/v.sum()])
 choices={'ray':A,'shared':Kinv(w,h,geo.fx.median(),geo.fy.median(),geo.cx.median(),geo.cy.median()),
 'center':Kinv(w,h,820,820,(w-1)/2,(h-1)/2),
 'wide':Kinv(w,h,738,738,914,1025),'narrow':Kinv(w,h,902,902,914,1025)}
 choices.update({'fold'+str(i):t for i,t in enumerate(arr[k+'fold'])})
 for basis,mat in choices.items():
  weights=wgt if basis=='ray' else omega(mat,x,y)
  total=weights[v].sum()
  for cat,mask in m.items():
   if cat=='ValidScene':continue
   val=weights[mask].sum()
   rows.append([k,basis,cat,mask.sum(),v.sum(),mask.sum()/v.sum(),val,total,val/total,((hit&mask).sum()/mask.sum())])
print('area data',len(rows),flush=True)
a=pd.DataFrame(rows,columns='scene basis AOI pixels denominator pixel_share solid_sr valid_sr solid_share hull_coverage'.split())
write(a,'G02_solid_angle')
write(pd.DataFrame(qc,columns='scene exact_rect_sr integrated_rect_sr integrated_valid_sr hull_coverage'.split()),'G03_integration_QA')
z=tab('R13')
for basis,b in a.groupby('basis'):
 for name in ['Table','Window']:
  d=b[b.AOI==name].set_index('scene')
  pa=z.AOIImageID.map(d.pixel_share)
  assert np.allclose(z[name+'Area__pixel'],pa,atol=1e-12,rtol=0)
  z[name+'Area__'+basis]=z.AOIImageID.map(d.solid_share)
  z['Log'+name+'Enrichment__'+basis]=np.log(z[name+'Share'].where(z[name+'Share']>0)/z[name+'Area__'+basis])
 z['AdjustedCompetition__'+basis]=z['LogTableEnrichment__'+basis]-z['LogWindowEnrichment__'+basis]
z.Participant=z.Participant.map(ids)
assert z.Participant.notna().all()
write(z,'new_geometry_input',private)
sys.path.insert(0,str(Path('src').resolve()))
from paper_analysis.revision.r1_models import _run_r,_settings
cfg=json.loads((loc/'revision.json').read_text(encoding='utf8'))
dirR=out/'area_model';dirR.mkdir()
_run_r(cfg,Path.cwd(),'area_basis',private/'new_geometry_input.csv',dirR,_settings(cfg))
print('R complete')