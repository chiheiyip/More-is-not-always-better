from common1213 import *
from scipy.stats import false_discovery_control
def new(k):return df(next((out/'area_model').glob(k+'*.csv')))
c=new('R13c')
c['q']=c.groupby(['area_basis','term'])['p.value'].transform(lambda s:false_discovery_control(s.to_numpy()))
write(c,'G04_BH_by_term')
o=df(loc/'02_eye_stage2/10_familyB_primary_models.csv')
pks=['outcome','term']
qa=[]
for k in ['R13a','R13b','R13c','R13d','Stage2']:
 newtab=c if k=='Stage2' else new(k)
 ref=o if k=='Stage2' else tab(k)
 cols={'R13a':['estimate','std.error'],'R13b':['estimate','p.value','SE'],'R13c':['estimate','p.value'],'R13d':['n','participants'],'Stage2':['estimate','p.value.BH']}[k]
 ix=pks if k not in ['R13b','R13d'] else ['outcome','contrast'] if k=='R13b' else ['outcome']
 pixel=newtab[newtab.area_basis=='pixel'].set_index(ix).sort_index().rename(columns={'q':'p.value.BH'})
 old=ref.set_index(ix).sort_index()
 assert pixel.index.equals(old.index)
 for key in cols:
  qa.append([k,key,len(pixel),np.nanmax(abs(pixel[key]-old[key]))])
print(qa)
write(pd.DataFrame(qa,columns=['reference','column','n','max_absolute_error']),'G05_refit_check')
for frame,idx,field,name in [(c,pks,'q','G06_BH_sensitivity'),(new('R13b'),['outcome','contrast'],'p.value','G07_Holm_sensitivity')]:
 a=frame.pivot(index=idx,columns='area_basis',values=field)
 b=a.drop(columns='pixel')
 x=a[['pixel','ray']].copy()
 x['min10']=b.min(axis=1);x['max10']=b.max(axis=1)
 x['significance_switch']=(x.pixel<.05)!=(x.ray<.05)
 write(x.reset_index(),name)
 print(x[(x.min10<.05)|(x.pixel<.05)].round(6))
print(new('R13d').groupby(['outcome','n','participants','singular'],dropna=False).size())
print(new('R13b').query("area_basis=='ray' and outcome=='LogWindowEnrichment'")[['contrast','estimate','lower.CL','upper.CL','p.value']])
g=df(data/'G02_solid_angle.csv').query("basis=='ray'").copy();g['wwr']=g.scene.str[-2:]
print(g.groupby(['AOI','wwr'])[['pixel_share','solid_share','hull_coverage']].mean())
print(df(data/'T04_pooled_by_condition.csv').head(5).to_string(index=False))
