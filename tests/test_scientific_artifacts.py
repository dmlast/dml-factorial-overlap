import unittest,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import pandas as pd,numpy as np
from dml_preprint.estimation import signals,CONTRASTS,average
class ArtifactTests(unittest.TestCase):
    def test_data_provenance(self):
        p=ROOT/'data_raw/ist';m=json.loads((p/'manifest.json').read_text())
        for f in m['files']:self.assertEqual(hashlib.sha256((p/f['file']).read_bytes()).hexdigest(),f['sha256'])
    def test_ist_unknown_and_counts(self):
        sys.path.insert(0,str(ROOT/'scripts'));from run_ist import clean
        d,X=clean();self.assertEqual(len(d),19435);self.assertEqual(d.death14.isna().sum(),2);self.assertEqual(d.death_depend6.isna().sum(),150)
        self.assertFalse(any(c.startswith(('D','F','EXP')) for c in X.columns));self.assertEqual(d.D.value_counts().sort_index().tolist(),[4860,4858,4855,4862])
    def test_final_mc_seeds_disjoint(self):
        a=pd.read_csv(ROOT/'output/results/mc_pilot_poly.csv',low_memory=False);b=pd.read_csv(ROOT/'output/results/mc_final_poly.csv',low_memory=False);s=pd.read_csv(ROOT/'output/results/mc_sensitivity_boost.csv',low_memory=False)
        self.assertFalse(set(a.seed)&set(b.seed));self.assertFalse(set(s.seed)&set(b.seed));self.assertEqual(b[['scenario','n','rep','seed']].drop_duplicates().seed.nunique(),7500)
    def test_saved_ist_scores_equal_report(self):
        a=np.load(ROOT/'output/results/ist_primary_scores.npz');t=pd.read_csv(ROOT/'tables/ist_effects.csv')
        for cn,c in CONTRASTS.items():
            q=average(a['phi'],c);r=t[(t.label=='primary')&(t.contrast==cn)&(t.method=='boost')].iloc[0];self.assertAlmostEqual(q['estimate'],r.estimate,places=12)
    def test_ari_reference_is_disjoint(self):
        p=ROOT/'output/results/ari_final_common.csv'
        if not p.exists():self.skipTest('ARI results are not available')
        d=pd.read_csv(p);self.assertEqual(len(d),4000);self.assertEqual(d.groupby(['scenario_id','regime']).size().unique().tolist(),[5]);self.assertEqual(d.N.unique().tolist(),[4000]);self.assertTrue(d.attack_rate.between(0,1).all());self.assertEqual(d.horizon_days.unique().tolist(),[365])
        self.assertFalse(set(d[d.replicate==0].epidemic_seed)&set(d[d.replicate>0].epidemic_seed))
if __name__=='__main__':unittest.main()
