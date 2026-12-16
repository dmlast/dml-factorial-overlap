"""Exact finite-support verification; no Monte Carlo sampling error."""
import json
import math
from pathlib import Path
import unittest
C = (1, -1, -1, 1)
P = ((.1, .2, .3, .4), (.25, .25, .25, .25))
M = ((2, 3, 4, 6), (1, 2, 3, 7))
def h(e): return 1 / sum(1 / v for v in e)
def contrast(m): return sum(c*v for c,v in zip(C,m))
THETA = sum(h(p)*contrast(m) for p,m in zip(P,M)) / sum(h(p) for p in P)
def moment(t, corrected, vary_mu=False):
    result = 0.
    for x,(p,m) in enumerate(zip(P,M)):
        v = (.02,-.02,0,0) if x == 0 else (0,0,0,0)
        e = tuple(a+t*b for a,b in zip(p,v))
        mu = tuple(a+t*b for a,b in zip(m,(.3,-.1,.4,.2))) if vary_mu else m
        for d in range(4):
            residual = C[d]*(m[d]-mu[d])/e[d]
            psi = h(e)*(contrast(mu)+residual-THETA)
            if corrected: psi += (contrast(mu)-THETA)*(h(e)**2/e[d]**2-h(e))
            result += .5*p[d]*psi
    return result
class DerivationIdentities(unittest.TestCase):
    def test_population_moment_and_derivatives(self):
        self.assertAlmostEqual(moment(0,True),0,places=14)
        step=1e-5
        naive=(moment(step,False)-moment(-step,False))/(2*step)
        self.assertAlmostEqual(naive,.5*(1-THETA)*.003456,places=10)
        self.assertGreater(abs(naive),.001)
        for vary_mu in (False,True):
            derivative=(moment(step,True,vary_mu)-moment(-step,True,vary_mu))/(2*step)
            self.assertLess(abs(derivative),1e-9)
    def test_equivalent_corrected_scores(self):
        e,mu,y=(.08,.22,.31,.39),(2.2,2.8,4.1,5.7),8.4
        for d in range(4):
            r=sum(h(e)**2/e[j]**2*((j==d)-e[j]) for j in range(4))
            residual=C[d]*(y-mu[d])/e[d]
            expanded=h(e)*(contrast(mu)+residual-THETA)+(contrast(mu)-THETA)*r
            simplified=h(e)*residual+(contrast(mu)-THETA)*h(e)**2/e[d]**2
            self.assertAlmostEqual(expanded,simplified,places=13)
            self.assertLessEqual(h(e)/e[d],1)
    def test_blp_influence_against_distribution_derivative(self):
        s,y,p=(-2.,1.,4.),(3.,-1.,8.),(.2,.5,.3)
        def params(weights):
            es=sum(w*a for w,a in zip(weights,s)); ey=sum(w*a for w,a in zip(weights,y))
            var=sum(w*(a-es)**2 for w,a in zip(weights,s))
            slope=sum(w*(a-es)*(z-ey) for w,a,z in zip(weights,s,y))/var
            return es,ey,var,slope
        es,ey,var,slope=params(p)
        for j in range(3):
            step=1e-5
            def perturb(t): return params(tuple((1-t)*p[k]+t*(k==j) for k in range(3)))
            plus,minus=perturb(step),perturb(-step)
            self.assertAlmostEqual((plus[1]-minus[1])/(2*step),y[j]-ey,places=8)
            expected=(s[j]-es)*(y[j]-ey-slope*(s[j]-es))/var
            self.assertAlmostEqual((plus[3]-minus[3])/(2*step),expected,places=8)
    def test_config_oracle_contrasts(self):
        cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/monte_carlo.json').read_text())
        avg_int=avg_joint=n=0
        for x1 in (-math.sqrt(1/3),math.sqrt(1/3)):
            for x2 in (-math.sqrt(1/3),math.sqrt(1/3)):
                for x3 in (0,1):
                    features=dict(intercept=1,x1=x1,x2=x2,x3=x3,x2_squared=x2*x2,x1_x2=x1*x2)
                    f,a,b,tau=(sum(v*features[k] for k,v in cfg['outcome'][part].items()) for part in ('baseline','a_effect','b_effect','interaction'))
                    m=(f,f+a,f+b,f+a+b+tau)
                    self.assertAlmostEqual(contrast(m),tau)
                    avg_int+=contrast(m); avg_joint+=m[3]-m[0]; n+=1
                    for name,spec in cfg['scenarios'].items():
                        for u in (-2,0,2):
                            logits=[sum(v*z for v,z in zip(row,(1,x1,x2,u))) for row in spec['logits']]
                            exps=[math.exp(v-max(logits)) for v in logits]
                            probs=[v/sum(exps) for v in exps]
                            self.assertAlmostEqual(sum(probs),1)
                            self.assertTrue(all(0<v<1 for v in probs))
                            if name in ('randomized','collider'): self.assertEqual(probs,[.25]*4)
        self.assertAlmostEqual(avg_int/n,cfg['oracle_population_means']['interaction'])
        self.assertAlmostEqual(avg_joint/n,cfg['oracle_population_means']['joint'])
