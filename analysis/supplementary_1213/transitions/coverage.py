"""T07 (original seconds contrasts) and T08 (transition coverage); split from check_fixed.py, unchanged."""
from common1213 import *
a=tab('R01i')
a=a[(a.NPairs>0)&(a.Contrast=='WWR75 - WWR15')]
write(a,'T07_original_seconds')
y=df(data/'T01_trial_level.csv')
rows=[]
for r,g in y.groupby('rule'):
 s=g.sum(numeric_only=True)
 assert s.entries+s.unk_window+s.timed_window*0<=s.window_events
 rows.append([r,len(g),s.edges,s.entries,s.Background_entries,s.Table_entries,s.Equipment_entries,s.unk_window,s.Background_entries/s.entries,s.Background_entries/(s.entries+s.unk_window)])
write(pd.DataFrame(rows,columns='rule trials edges identified background table equipment unknown fraction_known fraction_all'.split()),'T08_coverage')
print(pd.DataFrame(rows).round(4).to_string(index=False))
