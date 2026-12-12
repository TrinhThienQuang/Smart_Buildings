import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_temperature_preserving_energy import AllocationProblem,end_temperature


class TemperaturePreservingEnergyTests(unittest.TestCase):
    def problem(self):
        bc=np.array([[.0004,.00001],[.00001,.00035]])
        ba=np.array([[.00042,.000012],[.000012,.00037]])
        return AllocationProblem(bc,ba,np.array([292.,292.]),np.array([294.,294.]),
            np.array([294.,294.]),350.,np.array([260.]),np.array([260.]),
            [np.arange(2)],np.array([.7]),np.array([305.]),np.array([.9]),np.array([3.5]),
            np.full(2,125.4),np.full(2,.108),.75,5e-7,2.7e-7,100.)

    def test_inverse_coils_hold_every_room_temperature_with_cross_coupling(self):
        p=self.problem();f=np.array([.6,.5]);g,ts,*_=p.air(f);coil=p.required_coils(f)
        actual=end_temperature(p.bc,p.ba,p.free,g,ts,coil)
        np.testing.assert_allclose(actual,p.target,atol=1e-12,rtol=0.)
        self.assertGreaterEqual(p.constraints(f).min(),-1e-10)

    def test_optimization_removes_unnecessary_flow_without_temperature_tradeoff(self):
        p=self.problem();f=np.array([.6,.5]);r=p.optimize(f,150,1e-10)
        self.assertTrue(r.success,r.message)
        self.assertLess(p.cost(r.x),.95*p.cost(f))
        self.assertGreaterEqual(p.constraints(r.x).min(),-1e-6)
        g,ts,*_=p.air(r.x)
        np.testing.assert_allclose(end_temperature(p.bc,p.ba,p.free,g,ts,p.required_coils(r.x)),p.target,atol=1e-12,rtol=0.)


if __name__=='__main__':unittest.main()
