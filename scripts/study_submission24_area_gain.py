"""Explore area-pooled response gain without altering the RLS fit history."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from study_submission24_economics import ROOT,BASE,sha,write

OUT=ROOT/'experiments/evidence/v103-area-pooled-gain-20261211'
WRAPPER=Path(__file__).resolve()

ADDITION='''

class AreaPooledThermalPolicy(AdaptiveReserveThermalPolicy):
    def reset(self):
        super().reset()
        self.identification_theta = None
        self.pooled_gain_calls = 0
        self.pooled_gain_room_calls = 0

    def _update(self, temperature):
        # Keep the original identification coefficients and covariance intact.
        if self.identification_theta is not None:
            self.theta = self.identification_theta.copy()
        return super()._update(temperature)

    def _pool_forecast_gain(self):
        self.identification_theta = self.theta.copy()
        if self.layout is None:
            return
        area = self.layout[1]
        gain = self.theta[:, 1]
        shared = np.clip(np.median(gain * area) / area, .03, 3.)
        self.theta[:, 1] = .5 * gain + .5 * shared
        self.pooled_gain_calls += 1
        self.pooled_gain_room_calls += len(gain)

def make_policy(metadata, action_spec=None, **overrides):
    return AreaPooledThermalPolicy(metadata, action_spec, FROZEN_CONFIG,
        recovery_model=RECOVERY_MODEL, **dict(FROZEN_OPTIONS, **overrides))
'''


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError(OUT/'protocol.json')
    source=BASE.read_text()
    line='        aa, bb, cc = self.theta.T'
    assert source.count(line)==1
    marker='    def _update(self, temperature):\n'
    assert marker in source
    source=source.replace(marker,'    def _pool_forecast_gain(self):\n        pass\n\n'+marker,1)
    source=source.replace(line,'        self._pool_forecast_gain()\n'+line)+ADDITION
    compile(source,'area-pooled-controller','exec')
    controller=OUT/'controller-pooled.py';controller.write_text(source)
    # Parent class remains independently usable: a no-op forecast hook is
    # defined for it before any instance is created by the final factory.
    # Only AreaPooledThermalPolicy instances are constructed in these runs.
    write(OUT/'protocol.json',dict(
        hypothesis='Use cross-room geometry to regularize noisy actuation sensitivity, rather than correcting only the forecast intercept. Pool median(gain*relative_area)/relative_area with the independently fitted per-room gain, equal weight.',
        motivation='V61 observed14.8% RMS log gain-error reduction, all6geometry wins. It did NOT pass its20%prediction gate and had no reward qualification. This new half-shrink predictive controller is exploratory; the old result remains unchanged.',
        consistency='At each call, restore raw coefficients for the unchanged RLS identification. After identification, save raw coefficients and pool b only for current-state/free-state prediction, inverse allocation and all forecast queues. Actual commands feed every original history. Covariance is untouched.',
        scope='Current/past participant sensors, own commands and public metadata map only. No simulator gain, private material, labels, future weather or building-name lookup in the controller.',
        cases=[dict(pair=['building_train_1','fairbanks_1'],steps=4032),dict(pair=['building_train_1','phoenix_5'],steps=2016)],
        selection='Mean relative actual loss gain vs notebook24>=1%, neither case regresses by>1%, comfort-component delta<=0.0003 on either case. A passing result only justifies fresh fullmonth evaluation.',
        next='Require fullmonth weather/layout/seed transfer and a complete measured Kaggle projection before building any replacement notebook.',
        controller_sha256=sha(controller),wrapper_sha256=sha(WRAPPER),runner_sha256=sha(ROOT/'scripts/run_submission24_month.py'),
        source_sha256=sha(BASE),submission_modified=False,public_score=False))
    print(OUT/'protocol.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--case',type=int,choices=[0,1])
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:
        plan=json.loads((OUT/'protocol.json').read_text())
        controller=OUT/'controller-pooled.py'
        assert sha(controller)==plan['controller_sha256'] and sha(WRAPPER)==plan['wrapper_sha256']
        assert sha(ROOT/'scripts/run_submission24_month.py')==plan['runner_sha256']
        case=plan['cases'][args.case];building,weather=case['pair']
        subprocess.run([sys.executable,str(ROOT/'scripts/run_submission24_month.py'),
                        '--controller',str(controller),'--building',building,'--weather',weather,
                        '--steps',str(case['steps']),'--output',str(OUT/f'pooled-{args.case}.json')],check=True)
