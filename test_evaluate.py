import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import (split_indices, labels, prep, CAT, CNUM, canonical_name, clean_data,
                      synthetic_fixture, run_dataframe, regression_metrics, clf_metrics, classify_candidates)
class EvaluationTests(unittest.TestCase):
    def test_cli_preserves_input_and_hard_link(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.csv"
            synthetic_fixture(48).to_csv(source, index=False)
            original = source.read_bytes()
            alias = source.with_name("alias.json")
            alias.hardlink_to(source)
            for target in (source, alias):
                with self.subTest(target=target):
                    result = subprocess.run(
                        [sys.executable, str(Path(__file__).with_name("evaluate.py")),
                         str(source), "--output", str(target)],
                        capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("preserve the source CSV", result.stderr)
                    self.assertEqual(source.read_bytes(), original)

    def test_same_names_never_cross_partitions(self):
        frame=pd.DataFrame({'Name':[f'p{i//2}' for i in range(200)]})
        tr,va,te=split_indices(frame)
        self.assertEqual(len(set(tr)|set(va)|set(te)),len(frame))
        for a,b in [(tr,va),(tr,te),(va,te)]:
            self.assertFalse(set(frame.iloc[a].Name)&set(frame.iloc[b].Name))
    def test_training_quartile_boundaries(self):
        self.assertEqual(labels(np.array([57,58,59,63,64,68,69]),[58,63,68]).tolist(),[0,0,1,1,2,2,3])
    def test_classification_excludes_rating_and_value(self):
        self.assertNotIn('Overall_Rating',CNUM+CAT)
        self.assertNotIn('Value Per M$',CNUM+CAT)
    def test_unseen_category_transform(self):
        frame=pd.DataFrame({'Age':[20,25,26],'Future Potential':[65,70,72],'Total_Stats Score':[1300,1450,1700],'Position':['GK','ST','CM'],'Country':['A','A','B'],'Team':['X','Y','Z']})
        pipe=prep(CNUM,CAT).fit(frame.iloc[:2])
        self.assertEqual(pipe.transform(frame.iloc[2:]).shape[0],1)

    def test_name_normalization_prevents_duplicate_group_leakage(self):
        frame=pd.DataFrame({'Name':[name for i in range(30) for name in (f'  Player {i}',f'ＰＬＡＹＥＲ  {i} ')]})
        tr,va,te=split_indices(frame)
        names=frame.Name.map(canonical_name)
        self.assertEqual(names.nunique(),30)
        for a,b in [(tr,va),(tr,te),(va,te)]:
            self.assertFalse(set(names.iloc[a]) & set(names.iloc[b]))
    def test_missing_or_invalid_targets_rejected(self):
        for col,value in [('Name','  '),('Overall_Rating',float('inf')),('Value Per M$',-1),('Overall_Rating',101)]:
            with self.subTest(col=col,value=value):
                df=synthetic_fixture(30).astype(object);df.loc[0,col]=value
                with self.assertRaises(ValueError):
                    clean_data(df)
    def test_numeric_and_categorical_missing_input_handled(self):
        frame=synthetic_fixture(30).astype(object)
        frame.loc[0,'Age']='invalid'
        frame.loc[1,'Position']=' '
        cleaned=clean_data(frame)
        self.assertTrue(np.isnan(cleaned.loc[0,'Age']))
        self.assertTrue(pd.isna(cleaned.loc[1,'Position']))
        self.assertEqual(prep(CNUM,CAT).fit_transform(cleaned).shape[0],30)
    def test_macro_f1_uses_all_four_tiers(self):
        self.assertEqual(clf_metrics([0,0],[0,0])['macro_f1'],.25)
    def test_constant_target_r2_not_fabricated(self):
        self.assertIsNone(regression_metrics([2,2],[2,2])['r2'])
    def test_small_training_knn_candidates_bounded(self):
        self.assertIn('knn_5',classify_candidates(12))
        self.assertNotIn('knn_15',classify_candidates(12))
    def test_full_synthetic_validation_workflow(self):
        data=synthetic_fixture()
        result=run_dataframe(data,source='SYNTHETIC TEST ONLY')
        self.assertEqual(result['source'],'SYNTHETIC TEST ONLY')
        self.assertEqual(result['train']+result['validation']+result['test'],result['rows'])
        self.assertEqual(result['name_groups']['train']+result['name_groups']['validation']+result['name_groups']['test'],result['name_groups']['all'])
        self.assertEqual(result['regression_selected'],min(result['regression_validation'],key=lambda k:(result['regression_validation'][k]['rmse'],k)))
        self.assertEqual(result['classification_selected'],min(result['classification_validation'],key=lambda k:(-result['classification_validation'][k]['macro_f1'],k)))
        self.assertEqual(sum(result['tier_counts']['test']),result['test'])
        self.assertTrue(0<=result['classification_test']['macro_f1']<=1)
        self.assertNotIn('Fictional player',str(result))

if __name__=='__main__': unittest.main()

