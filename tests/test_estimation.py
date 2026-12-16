import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from dml_preprint.estimation import *
from dml_preprint.simulation import *

class EstimationTests(unittest.TestCase):
    def test_vector_matches_scalar_and_dr(self):
        from dml_preprint.scores import aipw_signal
        z=generate(40,7,'observed_confounding');p=signals(z['y'],z['d'],z['mu'],z['p'])
        expected=[aipw_signal(z['y'][i],z['d'][i]%2,z['d'][i]//2,z['mu'][i],z['p'][i]) for i in range(40)]
        np.testing.assert_allclose(p,expected)
    def test_crossfit_deterministic_and_out_of_fold(self):
        z=generate(500,12,'randomized');a=crossfit(z['x'],z['d'],z['y'],'poly',[.25]*4);b=crossfit(z['x'],z['d'],z['y'],'poly',[.25]*4)
        np.testing.assert_equal(a[0],b[0]);self.assertEqual(set(a[2]),set(range(5)))
        # Меняем исходы evaluation fold: его predictions не должны измениться.
        yy=z['y'].copy();yy[a[2]==0]+=1000
        c=crossfit(z['x'],z['d'],yy,'poly',[.25]*4);np.testing.assert_allclose(a[0][a[2]==0],c[0][a[2]==0])
    def test_oracle_average(self):
        z=generate(100000,3,'observed_confounding');p=signals(z['y'],z['d'],z['mu'],z['p']);a=average(p,CONTRASTS['interaction']);self.assertLess(abs(a['estimate']-.5),4*a['se'])
    def test_hte_known_linear_and_constant(self):
        s=np.linspace(-1,1,999);r=heterogeneity(2+3*s,s,[-1/3,1/3]);self.assertAlmostEqual(r['blp']['estimate'],3);self.assertEqual(r['status'],'ok')
        r=heterogeneity(np.ones(999)*.5,s,[-1/3,1/3]);self.assertAlmostEqual(r['gap']['estimate'],0);self.assertTrue(all(g['estimate']==.5 for g in r['gates']))
        self.assertEqual(heterogeneity(s,np.ones(999),[1,1])['status'],'degenerate_proxy')
    def test_known_uniform_overlap_equals_average(self):
        z=generate(1000,5,'randomized');ph=signals(z['y'],z['d'],z['mu'],z['p']);a=average(ph,CONTRASTS['interaction']);b=overlap(z['y'],z['d'],z['mu'],z['p'],CONTRASTS['interaction'],True)
        self.assertAlmostEqual(a['estimate'],b['estimate']);self.assertAlmostEqual(a['se'],b['se'])
    def test_overlap_truth_differs(self):
        self.assertAlmostEqual(overlap_truth('randomized'),.5);self.assertGreater(abs(overlap_truth('weak_overlap')-.5),.1)
    def test_group_covariance_gap(self):
        rng=np.random.default_rng(8);s=rng.normal(size=900);phi=s+rng.normal(size=900);r=heterogeneity(phi,s,[-.4,.4]);self.assertAlmostEqual(r['gap']['se']**2,r['gates'][0]['se']**2+r['gates'][2]['se']**2)
if __name__=='__main__':unittest.main()
