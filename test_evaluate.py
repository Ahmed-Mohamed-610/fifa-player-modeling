import unittest
import numpy as np
import pandas as pd
from evaluate import split_indices, labels, prep, CAT, CNUM
class EvaluationTests(unittest.TestCase):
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
if __name__=='__main__': unittest.main()
