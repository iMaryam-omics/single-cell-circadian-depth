import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from run_analysis import circular_error, thin, score, TIMES

class TestBenchmark(unittest.TestCase):
    def test_circular_error(self):
        np.testing.assert_array_equal(circular_error([0,18,6,12],[18,0,6,0]),[6,6,0,12])
    def test_thinning(self):
        x=np.array([[3,4],[1,8]])
        total=np.array([20,13])
        a,t=thin(x,total,1,np.random.default_rng(42))
        np.testing.assert_array_equal(a,x); np.testing.assert_array_equal(t,total)
        a,t=thin(x,total,.25,np.random.default_rng(42))
        self.assertTrue((a<=x).all())
        self.assertTrue((t<=total).all())
        self.assertTrue((a.sum(1)<=t).all())
    def test_uniform_probabilities(self):
        v=score(np.full((4,4),.25),0)
        self.assertAlmostEqual(v["brier"],.75)
        self.assertAlmostEqual(v["entropy"],1.)
    def test_folds_and_results(self):
        result=Path(__file__).resolve().parents[1]/"results"
        panels=pd.read_csv(result/"fold_genes.csv")
        self.assertEqual(len(panels),20)
        for row in panels.itertuples():
            self.assertNotIn(row.held_out_sample,row.training_samples.split(";"))
            self.assertEqual(len(row.training_samples.split(";")),9)
        df=pd.read_csv(result/"fold_repeats.csv")
        self.assertEqual(len(df),320)
        self.assertTrue(df.accuracy.between(0,1).all())
        self.assertTrue(df.entropy.between(0,1).all())
        self.assertTrue(df.brier.between(0,2).all())
        self.assertEqual(df["sample"].nunique(),10)
        self.assertEqual(df["collection_ZT"].nunique(),4)

if __name__=="__main__":
    unittest.main()
