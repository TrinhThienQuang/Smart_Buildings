from pathlib import Path
import json,datetime,hashlib
R=Path('/home/sora/Downloads/Smart_Buildings');D=R/'experiments/evidence/v91-observed-presence-heating-20261211';V89=R/'experiments/evidence/v89-startup-heating-guard-20261211';V78=R/'experiments/evidence/v78-startup-cooling-guard-20261211'
assert not D.exists();D.mkdir()
policy=(V89/'policy.py').read_text().replace('StartupHeatingGuardPolicy','ObservedPresenceHeatingPolicy').replace('not self.startup_heating_guard or not self.observed_vacant','not self.startup_heating_guard or self.last_presence is None or not self.observed_vacant')
policy=policy.replace('Protect heating through the first-hour delayed aggregate occupancy signal.','Protect startup heating only after actual building presence has been observed.')
(D/'policy.py').write_text(policy)
run=(V89/'run.py').read_text().replace('StartupHeatingGuardPolicy','ObservedPresenceHeatingPolicy').replace("PAIRS=[('building_train_7','atlanta_8'),('building_train_7','fairbanks_7')]","PAIRS=[('building_train_1','fairbanks_1'),('building_train_7','atlanta_8'),('building_train_7','fairbanks_7')]")
run=run.replace("receipt=read(V78/f'transfer/dev-{w}-candidate.json')","receipt=read(V78/f'transfer/dev-{w}-candidate.json') if index else read(V78/'train/full-fairbanks_1.json')").replace("assert sha(source)==receipt['sha256']","assert sha(source)==receipt.get('sha256',receipt.get('source_hash'))")
(D/'run.py').write_text(run)
protocol=dict(declared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='New prospective V91feedback. All three diagnostic cases were examined before policy choice, not holdouts. Preserve V89 train gate failure.',hypothesis='V89 spends first-hour heat on the initial session before any evidence people attend the building. Require at least one historical positive current aggregate count before adding heating protection. Keep all later V89startupheating logic exactly, including first12+observedvacant and valid current raw windows. No future counts, IDs, private room occupancy, labels or dates.',change='Exactly one additional condition self.last_presence is not None. This state already exists in V78 and is set only from participant current aggregate occupant count. No tuned temperature or extra timing threshold.',pairs=[['building_train_1','fairbanks_1'],['building_train_7','atlanta_8'],['building_train_7','fairbanks_7']],steps=8640,seed=42,gate=dict(minimum_each_paired_dev_gain_vs_v78=0.,minimum_pooled_paired_dev_gain_vs_v78=.005,require_strict_positive_each_dev=True,require_original_fulltrain5_gate=True),decision='Require original train5>=5%gainvsV22,4wins,max5%reg,LOO<=0 and both paired diagnostic dev positive plus>=.5%pooledvsV78. Failed candidate rejected unchanged. Only a pass proceeds stress8/full development10/runtime; notebook preparation remains conditional. User submits Kaggle.',preflight='Disabled exact monthly parent replay; deterministic reset; no heating protection before first actual positive count; protected scope matches V89 after evidence of presence. Validate finite commands, offguards, raw offsets and session13.',verification='Frozen policy/runner/physical/baseline source manifests at start/end. Capture actual official reward everycall, canonical metadata/initial/exogenous inputs exact, all8640 own-history commands replayed before receipt, protobuf ULP reconstruction. Full feedback from reset, no selecting favorable days.')
(D/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
# Preserve all physical and policy sources from the already independently audited parent.
bindings={}
for parent in [V78/'manifest.json',V89/'manifest.json',V89/'cold-manifest.json']:
 for path,digest in json.loads(parent.read_text()).items():
  p=Path(path);assert p.is_absolute() and hashlib.sha256(p.read_bytes()).hexdigest()==digest,p
  bindings[str(p)]=digest
for p in [D/'policy.py',D/'run.py',D/'protocol.json',V89/'final-assessment.json',V89/'risk-context.json']:
 bindings[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
(D/'manifest.json').write_text(json.dumps(bindings,indent=2)+'\n')
print(D,len(bindings))
