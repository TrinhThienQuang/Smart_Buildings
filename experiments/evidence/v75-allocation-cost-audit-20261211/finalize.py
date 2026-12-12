import json,hashlib,sys,inspect
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');D=Path('/tmp/cost-normalization-audit');sys.path.insert(0,str(R))
from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=read(D/'report.json');corrected=read(D/'corrected-denver/report.json');proof=read(D/'price_verification.json')
assert proof['all_prices_match']
assert all(r['annual_actual_to_proxy_heat_ratio'][2]<1 for r in base['normalization'])
rows=[]
for row in base['replays']:
 if row['weather']=='denver_2':
  row=corrected['replays'][0]
 else:
  # The originalproxy test found zero positiveutility. Since exactnominalgas
  # coefficient is smaller at everyhour/day/month, exactutility cannot exceed
  # proxyutility, independent of the one-call tariff alignment correction.
  assert row['stat']['all']['positive_skip_utility_calls']==0
  assert row['stat']['all']['nominal_skip_utility_sum']==0
 rows.append(row)
sources=base['sources'].copy()
for cls in LayoutRecoveryPolicy.__mro__:
 if cls is object:continue
 f=Path(inspect.getsourcefile(cls));sources[str(f)]=sha(f)
for row in base['normalization']:
 f=R/f'results/vacancy-thermal-20261208/full-{row["building"]}-{row["weather"]}/metadata.json';sources[str(f)]=sha(f)
for f in ('run.py','run-exact-denver.py','verify_prices.py','normalization.json','price_verification.json'):
 sources[str(D/f)]=sha(D/f)
manifest=read(R/'experiments/evidence/v63-layout-panel-20261211/manifest.json')
assert all(sha(R/f)==h for f,h in manifest.items())
loss=sum(r['score'] for r in rows)
summary=dict(exact_action_replays=sum(r['serialized_actions_matched'] for r in rows),room_calls=sum(r['stat']['all']['room_calls'] for r in rows),
 positive_coil_room_calls=sum(r['stat']['all']['positive_coil_calls'] for r in rows),below_proxy_marginal_room_calls=sum(r['stat']['all']['below_proxy_marginal_calls'] for r in rows),
 below_exact_nominal_marginal_room_calls=sum(r['stat']['all']['below_exact_nominal_marginal_calls'] for r in rows),
 original_proxy_skip_fraction_of_five_case_score=sum(r['stat']['all']['proxy_skip_nominal_score_credit'] for r in rows)/loss,
 exact_nominal_skip_fraction_of_five_case_score=sum(r['stat']['all']['nominal_skip_score_credit'] for r in rows)/loss,
 size_ratio_min=min(r['pure_size_correction_relative_to_39room4AHU'] for r in base['normalization']),size_ratio_max=max(r['pure_size_correction_relative_to_39room4AHU'] for r in base['normalization']))
report=dict(scope='Read-only source audit and feedback-tape replay, no simulator or policy editing. Room comfort is approximated by uniform occupancy solely for unit normalization. Existing state and airflow are fixed for coiloff opportunity. No observed control/reward saving or global upper bound.',
 summary=summary,normalization=base['normalization'],replays=rows,sources=sources,price_verification=proof,
 formula='comfortslope=wp*maxProductivity/(maxProductivity-minProductivity)/(deviationRef*N); electricCoeff=we*pe/(Emax*pe+Gmax*pg)+wc*ce/(Emax*ce+Gmax*cg); gasCoeff analogous. Actualenergy weights include sumweights division. Pure size correction=(N/AHU)/(39/4).',
 participant_availability='Participant metadata exposes zone/AHU counts and clock/timezone/holidays. It lacks reward normalization, price tables, rewardweights and absolute current month. Source-level normalization/tariffs are diagnostic only. No scenario-specific lookup proposed.',
 corrections='An initialglob included.log paths and an initialmonth assertion appliedJanuary to allpairs; both stopped prior incompleteaggregate. Initialtime pricing usedactiontimestamp; independent source/meter check identifiedrewardtimestamp afterwait_time at t+1. ExactDenver pricing and zero-utility monotonicproof for4remainingpairs repairthefinalaggregate. Allattemptsources/logs retained.',
 conclusion='Large room-count energyweight bug disproved by AHU-scaled normalization. Pure room/AHU adjustment is small. Individualcoil omission lacks material budget on5knownmonths under originalproxy; priority shouldshift to othermechanisms.',
 packages=dict(python=sys.version,numpy=np.__version__),new_physical_simulations=0,actual_control_gain_proven=False,finalizer_sha256=sha(Path(__file__)))
(D/'final-report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(summary,indent=2))
