"""Report direct feedback, action-equivalent reuse and offline estimates separately."""
from pathlib import Path
from report import D,read,sha,load,compare
import json, numpy as np
f=D/'final'
compare('balanced')
compare('final')
original=read(D/'balanced/report.json')
assert original['n']==10
physical=read(f/'report.json')
controller=sha(f/'controller.py')
assert controller==physical['controller_sha256']
direct={r['weather']:r for r in physical['rows']}
rows=[]
for prev in original['rows']:
    w=prev['weather']
    r=dict(weather=w,building=prev['building'],baseline=prev['before'],water_closing=prev['after'])
    if w in direct:
        m=direct[w]
        r.update(result=m['after'],method='direct',simulation=m['new_receipt'],recirc_changes=m['recirc_changes'])
    else:
        p=D/'meter'/(w+'.json')
        b=read(p)
        assert b['base_sha']==prev['raw_sha256'] and b['controller_sha256']==controller and b['steps']==8640
        if 'measured_score' in b:
            assert b['verified_identical_actions']==8640 and b['meter_check_mean_abs_error']<1.e-7
            sr=read(D/b['matched_source'])
            assert sr['score']==b['measured_score'] and sr['raw_sha256']==b['measured_raw_sha256']
            r.update(result=b['measured_score'],method='verified_all_actions',simulation=str(D.name+'/'+b['matched_source']))
        else:
            assert b['only_recirculation_changed'] and b['min_gap_K']>.001
            r.update(result=b['estimated_score'],method='meter_estimate',simulation=None)
        r.update(meter_evidence=str(p.relative_to(D)),recirc_changes=b['changed'])
    r['gain']=1-r['result']/r['baseline']
    rows.append(r)
def avg(key,group):
    return float(np.mean([row[key] for row in group]))
def summary(group):
    a,b=avg('baseline',group),avg('result',group)
    return dict(n=len(group),old=a,new=b,gain=1-b/a,better=sum(x['gain']>0 for x in group),
                relative=.00958*b/a,absolute=.00958+(b-a))
feedback=[row for row in rows if row['method']!='meter_estimate']
s=summary(rows)
s.update(matched=summary(feedback),direct=summary(list(x for x in rows if x['method']=='direct')),
         water_closing_measured=original['after'],controller_sha256=controller,
         by_building={k:summary([row for row in rows if row['building']==k]) for k in sorted(set(row['building'] for row in rows))},
         public24=0.00958,public25=None,
         note='Forecast using public24 as anchor. Use the midpoint of proportional and absolute transfer as a rough estimate. Only direct and verified_all_actions have matching full simulator rewards. Other values use measured room trajectories and recompute fan and cooling energy, with no adjustment at the last step if temperature unavailable.',
         rough_projection=(s['absolute']+s['relative'])/2,
         no_extra_air_gain_on_estimated_rows=.00958*(sum(x['water_closing'] if x['method']=='meter_estimate' else x['result'] for x in rows)/sum(x['baseline'] for x in rows)))
assert s['matched']['n']>=6 and s['matched']['gain']>0 and s['gain']>0 and s['new']<original['after']
print(json.dumps(s,indent=2))
s['rows']=rows
(f/'selection.json').write_text(json.dumps(s,indent=2)+'\n')
