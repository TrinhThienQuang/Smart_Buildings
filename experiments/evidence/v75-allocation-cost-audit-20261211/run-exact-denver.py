import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[k]='1'
import ast,json,re,sys,hashlib,datetime,holidays
from pathlib import Path
import numpy as np
R=Path('/home/sora/Downloads/Smart_Buildings');sys.path.insert(0,str(R))
from smart_buildings.learning.layout_recovery_policy import LayoutRecoveryPolicy
D=Path('/tmp/cost-normalization-audit/corrected-denver')
def read(f):return json.loads(Path(f).read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def constants(f):
 tree=ast.parse(Path(f).read_text());out={}
 for node in tree.body:
  if isinstance(node,(ast.Assign,ast.AnnAssign)):
   names=[x.id for x in node.targets if isinstance(x,ast.Name)] if isinstance(node,ast.Assign) else [node.target.id]
   try:v=ast.literal_eval(node.value)
   except (ValueError,TypeError):continue
   out.update({k:v for k in names})
 return out
el=constants(R/'smart_buildings/smart_control/reward/electricity_energy_cost.py')
ga=constants(R/'smart_buildings/smart_control/reward/natural_gas_energy_cost.py')
co=constants(R/'smart_buildings/smart_control/utils/constants.py')
pe=np.array([el['WEEKDAY_PRICE_BY_HOUR'],el['WEEKEND_PRICE_BY_HOUR']])/100/1000/3600
ce=np.array(el['CARBON_EMISSION_BY_HOUR'])/1e6/3600
pg=np.array(ga['GAS_PRICE_BY_MONTH_SOURCE'])/co['KWH_PER_KFT3_GAS']/co['JOULES_PER_KWH']
cg=co['GAS_CO2']/co['KWH_PER_KFT3_GAS']/co['JOULES_PER_KWH']
P=read(R/'experiments/evidence/v32-joint-without-pressure-20261210/protocol.json')
model=read(R/'experiments/evidence/v60-layout-load-recovery-20261211/model.json')
sources={}
def configuration(m):
 f=R/'smart_buildings/training_scenarios'/m['building']/m['weather']/'config.gin';s=f.read_text();sources[str(f)]=sha(f)
 vals={}
 for line in s.splitlines():
  match=re.match(r'^([a-z_]+)\s*=\s*([^#]+)',line)
  if match:
   try:vals[match[1]]=ast.literal_eval(match[2].strip())
   except (ValueError,SyntaxError):pass
 assert all(vals[k]==v for k,v in m['weights'].items())
 assert not any(k in s for k in ('ElectricityEnergyCost.weekday_energy_prices','ElectricityEnergyCost.weekend_energy_prices','ElectricityEnergyCost.carbon_emission_rates','NaturalGasEnergyCost.gas_price_by_month'))
 return vals

def factors(m,vals):
 N=len(m['meta']['zone_action_indices']);A=len(m['meta']['ahu_zone_assignments'])
 wp,we,wc=[vals[k] for k in ('productivity_weight','energy_cost_weight','carbon_emission_weight')];sw=wp+we+wc;wp,we,wc=wp/sw,we/sw,wc/sw
 E,G=vals['max_electricity_rate'],vals['max_natural_gas_rate']
 slope=wp*vals['max_productivity_personhour_usd']/(vals['max_productivity_personhour_usd']-vals['min_productivity_personhour_usd'])/(vals['productivity_deviation_ref']*N)
 ec=we*pe[None,:,:]/(E*pe[None,:,:]+G*pg[:,None,None])+wc*ce[None,None,:]/(E*ce[None,None,:]+G*cg)
 gc=we*pg[:,None,None]/(E*pe[None,:,:]+G*pg[:,None,None])+wc*cg/(E*ce[None,None,:]+G*cg)
 return N,A,slope,ec,gc

rows=[]
for metadata_file in sorted((R/'results/vacancy-thermal-20261208').glob('full-*/metadata.json')):
 folder=metadata_file.parent
 m=read(folder/'metadata.json');sm=read(folder/'summary.json');assert sha(folder/'metadata.json')==sm['metadata_sha256']
 vals=configuration(m);N,A,slope,ec,gc=factors(m,vals)
 assert vals['max_electricity_rate']==80000*A and vals['max_natural_gas_rate']==205000*A
 mo=int(vals['start_timestamp'][5:7])-1
 def qr(x):return np.quantile(x,[0,.5,1]).tolist()
 row=dict(building=m['building'],weather=m['weather'],N=N,AHUs=A,rooms_per_AHU=N/A,max_electricity_w=vals['max_electricity_rate'],max_gas_w=vals['max_natural_gas_rate'],weights=m['weights'],uniform_room_small_deviation_comfort_slope=slope,start=vals['start_timestamp'],
           pure_size_correction_relative_to_39room4AHU=(N/A)/(39/4),
           annual_all_month_daytype_hour_electric_coefficient=qr(ec),annual_gas_coefficient=qr(gc),
           annual_actual_to_proxy_electric_ratio=qr(ec/(slope/6000)),annual_actual_to_proxy_heat_ratio=qr(gc/(slope/10000)),
           start_month_actual_to_proxy_electric_ratio=qr(ec[mo]/(slope/6000)),start_month_actual_to_proxy_heat_ratio=qr(gc[mo]/(slope/10000)))
 rows.append(row)
 print('config',m['building'],m['weather'],N,A,'size',row['pure_size_correction_relative_to_39room4AHU'],'heat_ratio',row['start_month_actual_to_proxy_heat_ratio'],flush=True)
(D/'normalization.json').write_text(json.dumps(dict(rows=rows,sources=sources,normalization_scales_per_AHU=True,large_N_factor_not_justified=True),indent=2))

def room_cost(pred,lo,hi):
 dev=np.maximum(lo-pred,0)+np.maximum(pred-hi,0)
 return dev+np.maximum(dev-5,0)**2/5

rolls=[]
for b,w in P['pairs'][3:4]:
 m=read(R/f'results/vacancy-thermal-20261208/full-{b}-{w}/metadata.json');vals=configuration(m);N,A,slope,ec,gc=factors(m,vals)
 p=LayoutRecoveryPolicy(m['meta'],None,m['config'],recovery_model=model,**P['options'])
 f=R/f'experiments/evidence/v63-layout-panel-20261211/full-{w}.npz';receipt=read(f.with_suffix('.json'));assert sha(f)==receipt['source_hash'];sources[str(f)]=sha(f)
 with np.load(f) as z: obs,actions,discrete,reward=[z[k] for k in ('observations','actions','discrete','reward')]
 # Capture same allocator arguments/results as the actual normal controller.
 allocate=p._allocate;allocated=[]
 def capture(*args):
  result=allocate(*args);allocated.append(args);return result
 p._allocate=capture
 stat={k:dict(room_calls=0,positive_coil_calls=0,below_proxy_marginal_calls=0,below_exact_nominal_marginal_calls=0,positive_skip_utility_calls=0,coil_kwh=0.,below_proxy_coil_kwh=0.,below_exact_nominal_coil_kwh=0.,positive_skip_coil_kwh=0.,proxy_skip_utility_sum=0.,nominal_skip_utility_sum=0.,positive_skip_comfort_increase_sum=0.) for k in ('all','occupied_comfort')}
 firstmonth=int(vals['start_timestamp'][5:7])-1
 timestamps=[datetime.datetime.fromisoformat(vals['start_timestamp'])+datetime.timedelta(minutes=5*(t+1)) for t in range(len(actions))]
 calendar=holidays.US()
 gas_marginal=[float(gc[stamp.month-1,int(not(stamp.weekday()<5 and stamp.date() not in calendar)),stamp.hour])/slope for stamp in timestamps]
 rowdata=[]
 for t in range(len(actions)):
  allocated.clear();action=p.get_action(obs[t]);np.testing.assert_array_equal(action['continuous_action'],actions[t]);np.testing.assert_array_equal(action['discrete_action'],discrete[t])
  now=p.diagnostic['now'];free=p.diagnostic['free'];g,ts,coil=p._physical(action,obs[t],now)
  bb=p.theta[:,1]/1000;gain=bb/(1+bb*g)
  hour=int(np.floor((np.arctan2(obs[t,p.hod_sin_idx],obs[t,p.hod_cos_idx])%(2*np.pi))*24/(2*np.pi)+1e-6))%24
  nominal_heat=gas_marginal[t]
  lower=np.zeros(N);upper=np.zeros(N)
  for args in allocated:
   _,ii,_,_,ll,uu,_,_=args;lower[ii]=ll;upper[ii]=uu
  pred=(free+bb*(coil+g*ts))/(1+bb*g);no_coil=(free+bb*g*ts)/(1+bb*g)
  comfort_increase=room_cost(no_coil,lower,upper)-room_cost(pred,lower,upper)
  utility=coil/10000-comfort_increase
  exactutility=coil*nominal_heat-comfort_increase
  positive=coil>1.
  skip=positive&(utility>1e-10)
  low=positive&(gain<1e-4)
  exactlow=positive&(gain<nominal_heat)
  occupied=bool(obs[t,p.comfort_now_idx]>.5 and obs[t,p.occupancy_index]*p.occupancy_std+p.occupancy_mean>1e-8)
  for name in ('all','occupied_comfort'):
   if name=='occupied_comfort' and not occupied:continue
   s=stat[name];s['room_calls']+=N;s['positive_coil_calls']+=int(positive.sum());s['below_proxy_marginal_calls']+=int(low.sum());s['below_exact_nominal_marginal_calls']+=int(exactlow.sum());s['positive_skip_utility_calls']+=int(skip.sum());s['coil_kwh']+=float(coil.sum()/12000);s['below_proxy_coil_kwh']+=float(coil[low].sum()/12000);s['below_exact_nominal_coil_kwh']+=float(coil[exactlow].sum()/12000);s['positive_skip_coil_kwh']+=float(coil[skip].sum()/12000);s['proxy_skip_utility_sum']+=float(utility[skip].sum());s['nominal_skip_utility_sum']+=float(np.maximum(exactutility,0)[positive].sum());s['positive_skip_comfort_increase_sum']+=float(comfort_increase[skip].sum())
 for ss in stat.values():
  ss['proxy_skip_nominal_score_credit']=ss['proxy_skip_utility_sum']*slope/len(actions);ss['proxy_skip_nominal_fraction_of_score']=ss['proxy_skip_nominal_score_credit']/receipt['score'];ss['nominal_skip_score_credit']=ss['nominal_skip_utility_sum']*slope/len(actions);ss['nominal_skip_fraction_of_score']=ss['nominal_skip_score_credit']/receipt['score']
 result=dict(building=b,weather=w,steps=len(actions),serialized_actions_matched=len(actions),score=receipt['score'],uniform_room_slope=slope,stat=stat)
 rolls.append(result);(D/f'replay-{w}.json').write_text(json.dumps(result,indent=2));print('replay',w,stat,flush=True)
(D/'report.json').write_text(json.dumps(dict(scope='Corrected price timing uses exact scenario origin plus five-minute(t+1) reward timestamp and officialUS workday calendar. Read-only original-cost roomcoil omission opportunity. Causal observer and own actions replayed exactly. Nominal uniform room occupancy only; no changed dynamics/rebound/savedpump term or causal reward estimate. Normalization configuration is not participant metadata, source audit only.',normalization=rows,replays=rolls,sources=sources,script_sha256=sha(Path(__file__)),actual_control_gain_proven=False),indent=2))
