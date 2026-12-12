"""Bind the prospective datasets and all source files without fitting or grading."""
from pathlib import Path
import ast,hashlib,json
D=Path('/tmp/v79-action-residual')
ROOT=Path('/home/sora/Downloads/Smart_Buildings')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
write=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
protocol=read(D/'protocol.json')
source_index=ROOT/'experiments/evidence/v57-opening-risk-20261211/report.json'
rows=read(source_index)['sources']
files={str(source_index):sha(source_index)}
cases=[]

def bind(path,expected=None):
    path=Path(path)
    digest=sha(path)
    if expected is not None:
        assert digest==expected
    files[str(path)]=digest
    return str(path)

for index in protocol['normal_fit_indices']+protocol['normal_test_indices']:
    row=rows[index]
    folder=ROOT/row['profile']
    summary=read(folder/'summary.json')
    assert summary['steps']==8640
    meta=bind(folder/'metadata.json',summary['metadata_sha256'])
    trajectory=bind(folder/'trajectory.npz',row['sha256'])
    assert row['sha256']==summary['trajectory_sha256']
    bind(folder/'summary.json')
    metadata=read(meta)
    split='train' if index in protocol['normal_fit_indices'] else 'test'
    assert metadata['building'] in ([f'building_train_{i}' for i in (1,2,4,5)] if split=='train' else ['building_train_7','building_train_8'])
    cases.append(dict(id=f'normal-{index:02d}',kind='normal',split=split,building=metadata['building'],
                      profile_index=index,metadata=meta,trajectory=trajectory))
parent_path=ROOT/'experiments/evidence/v35-controlled-excitation-20261211/protocol.json'
parent=read(parent_path)
bind(parent_path)
reference=ROOT/parent['reference_profile']
reference_summary=read(reference/'summary.json')
prefix=bind(reference/'trajectory.npz',reference_summary['trajectory_sha256'])
metadata=bind(reference/'metadata.json',reference_summary['metadata_sha256'])
bind(reference/'summary.json')
for family in ('v35','v45'):
    if family=='v45':
        report_path=ROOT/'experiments/evidence/v45-orthogonal-spatial-20261211/report.json'
        report=read(report_path)
        bind(report_path)
    for split,key in [('train','train_'+family),('test','test_'+family)]:
        for origin in protocol[key]:
            folder=(ROOT/f'experiments/evidence/v45-orthogonal-spatial-20261211/origin-{origin}'
                    if family=='v45' else ROOT/parent['result_root']/f'origin-{origin}')
            summary=read(folder/'summary.json')
            bind(folder/'summary.json')
            for arm in ('baseline','excited'):
                digest=(report['rows'][str(origin)]['sha256'][arm+'.npz'] if family=='v45'
                        else summary['branch_hashes'][arm])
                raw=bind(folder/(arm+'.npz'),digest)
                cases.append(dict(id=f'{family}-{origin}-{arm}',kind='branch',split=split,
                                  family=family,origin=origin,arm=arm,building='building_train_1',
                                  horizon=160 if family=='v45' else 36,metadata=metadata,
                                  trajectory=raw,prefix=prefix))
write(D/'cases.json',cases)
for file in sorted(D.glob('*.py')):
    ast.parse(file.read_text())
    bind(file)
for file in (D/'protocol.json',D/'cases.json'):
    bind(file)
for file in sorted((ROOT/'smart_buildings/learning').glob('*.py')):
    bind(file)
write(D/'manifest.json',dict(sources=files,case_count=len(cases),normal_fit=10,normal_test=10,
                            branch_fit_arms=10,branch_test_arms=6,fit_or_grade_performed=False))
print('Frozen cases',len(cases),'manifest',sha(D/'manifest.json'))
print('Protocol',sha(D/'protocol.json'))
