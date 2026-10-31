"""Independent reference and edge-case checks for statistical code."""
import sys
from pathlib import Path
import unittest
import numpy as np
from sklearn.naive_bayes import GaussianNB
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beta_binomial import posterior, summary, density
from naive_bayes import NaiveBayes
from generate_data import generate_dataset, check_dataset


class ModelTests(unittest.TestCase):
    def test_beta_update(self):
        self.assertEqual(posterior(2,3,4,10),(6,9))
        self.assertAlmostEqual(summary(6,9)['mean'],.4)
        self.assertAlmostEqual(summary(6,9)['mode'],5/13)
        grid=np.linspace(.000001,.999999,10000)
        self.assertAlmostEqual(np.trapezoid(density(grid,6,9),grid),1,places=5)

    def test_beta_boundaries(self):
        self.assertEqual(summary(1,3)['mode'],0)
        self.assertEqual(summary(3,1)['mode'],1)
        self.assertIsInstance(summary(.5,.5)['mode'],str)
        self.assertIsInstance(summary(1,1)['mode'],str)
        for args in [(0,1,1,2),(1,1,3,2),(1,1,.5,2),(1,1,1,-1)]:
            with self.assertRaises(ValueError):
                posterior(*args)

    def test_numeric_nb_against_sample_variance_reference(self):
        data=generate_dataset()
        features=['f1','f2','f3','f4']
        own=NaiveBayes(features).fit(data,data.y)
        ref=GaussianNB(var_smoothing=0).fit(data[features],data.y)
        # GaussianNB uses n; convert its fitted variances to the slides' n-1.
        ref.var_ *= (ref.class_count_/(ref.class_count_-1))[:,None]
        np.testing.assert_allclose(own.predict_proba(data),ref.predict_proba(data[features]),atol=1e-12)

    def test_task3a_slide_variance_and_probability(self):
        from sklearn.model_selection import train_test_split
        data=generate_dataset()
        train,test=train_test_split(data.index,test_size=.2,random_state=12,stratify=data.y)
        model=NaiveBayes(('f1','cat')).fit(data.loc[train],data.loc[train,'y'])
        np.testing.assert_allclose(model.variances[:,0],
                                   [37.60064393960364,38.38748603455509])
        self.assertEqual(test[0],1143)
        self.assertAlmostEqual(model.predict_proba(data.loc[[1143]])[0,1],
                               0.21114545366336337,places=12)

    def test_sample_variance_needs_two_per_class(self):
        data=generate_dataset()
        one=data.loc[data.y==1].iloc[:1]
        small=__import__('pandas').concat([data.loc[data.y==0].iloc[:3],one])
        with self.assertRaisesRegex(ValueError,'two observations'):
            NaiveBayes().fit(small,small.y)

    def test_smoothing_and_one_class(self):
        data=generate_dataset()
        train=data.loc[~((data.y==1)&(data.cat=='A'))]
        point=data.loc[data.cat=='A'].iloc[:1]
        raw=NaiveBayes(alpha=0).fit(train,train.y).predict_proba(point)[0,1]
        smooth=NaiveBayes(alpha=1).fit(train,train.y).predict_proba(point)[0,1]
        self.assertEqual(raw,0)
        self.assertGreater(smooth,0)
        with self.assertRaises(ValueError):
            NaiveBayes().fit(data.loc[data.y==1],data.loc[data.y==1].y)

    def test_data_contract_and_seed(self):
        first=generate_dataset(); second=generate_dataset()
        self.assertTrue(first.equals(second))
        counts, cats, signs=check_dataset(first)
        self.assertEqual(counts.loc[1,'count'],300)
        self.assertEqual(cats.loc['A',1],3)
        self.assertGreater(signs.loc[1],.8)
        self.assertLess(signs.loc[0],.2)


if __name__=='__main__':
    unittest.main()
