import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from identify_excited_thermal_response import features,fit_response


class ExcitedResponseTests(unittest.TestCase):
    def test_impulse_bank_is_causal_and_decays(self):
        q=np.zeros((120,2));q[3,0]=1.
        before=features(q,[2,12,72]);q[60:]=100.
        after=features(q,[2,12,72])
        np.testing.assert_array_equal(before[:60],after[:60])
        self.assertTrue(np.all(before[:3]==0.))
        self.assertTrue(np.all(before[4:,0]<before[3:-1,0]))

    def test_nonnegative_fit_recovers_stable_known_response_on_new_excitation(self):
        rng=np.random.default_rng(42);gains=np.array([[.2,1.1,.5],[.3,.4,1.2]])
        xs=[features(rng.normal(size=(150,2)),[2,12,72]) for _ in range(3)]
        ys=[np.einsum('tzm,zm->tz',x,gains) for x in xs]
        fit=fit_response(xs,ys,0.)
        fresh=features(rng.normal(size=(75,2)),[2,12,72])
        np.testing.assert_allclose(fit,gains,rtol=1e-9,atol=1e-9)
        np.testing.assert_allclose(np.einsum('tzm,zm->tz',fresh,fit),
                                   np.einsum('tzm,zm->tz',fresh,gains),atol=1e-10)


if __name__=='__main__':unittest.main()
