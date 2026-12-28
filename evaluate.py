"""Validation-first portfolio extension to the FIFA course assignment.
Only use a lawfully obtained Fifa.csv; no player names or rows emitted.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import Ridge, Lasso, LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, f1_score, accuracy_score

CAT=['Position','Country','Team']
RNUM=['Age','Overall_Rating','Future Potential','Total_Stats Score']
CNUM=['Age','Future Potential','Total_Stats Score']
TARGET='Value Per M$'
RATING='Overall_Rating'

def split_indices(df):
    dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(df,groups=df.Name))
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43).split(df.iloc[dev],groups=df.iloc[dev].Name))
    tr,va=dev[a],dev[b]
    assert not any(set(df.iloc[x].Name)&set(df.iloc[y].Name) for x,y in [(tr,va),(tr,test),(va,test)])
    return tr,va,test

def prep(num,cat):
    return ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),
                              ('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),cat)])
def regression_metrics(y,p):
    return dict(mae=float(mean_absolute_error(y,p)),rmse=float(root_mean_squared_error(y,p)),r2=float(r2_score(y,p)))
def clf_metrics(y,p):
    return dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,average='macro',zero_division=0)))
def labels(x,q):
    return np.searchsorted(q,x,side='left')
def run(path):
    df=pd.read_csv(path).drop_duplicates()
    if set(CAT+RNUM+[TARGET,'Name'])-set(df.columns): raise ValueError('Missing required schema')
    if not np.isfinite(df[[RATING,TARGET]].to_numpy()).all() or (df[TARGET]<0).any(): raise ValueError('Invalid targets')
    tr,va,te=split_indices(df)
    train,val,test=(df.iloc[i] for i in [tr,va,te]); dev=pd.concat([train,val])
    # Keep rating boundaries fixed from training; value and rating are never classifier inputs.
    q=np.quantile(train[RATING],[.25,.5,.75])
    if len(set(q)) != 3: raise ValueError('Non-distinct training rating quartiles')
    ys=[labels(x[RATING].to_numpy(),q) for x in [train,val,dev,test]]
    def regression_candidates():
        return {'median':DummyRegressor(strategy='median'),'linear':LinearRegression(),**{f'ridge_{a}':Ridge(alpha=a) for a in [.1,1,10,100]},**{f'lasso_{a}':Lasso(alpha=a,max_iter=5000) for a in [.01,.1,1]}}
    def classify_candidates():
        return {'majority':(DummyClassifier(strategy='most_frequent'),CNUM,[]),'logistic':(LogisticRegression(max_iter=1000),CNUM,CAT),'gaussian_nb':(GaussianNB(),CNUM,[]),**{f'knn_{k}':(KNeighborsClassifier(n_neighbors=k,n_jobs=2),CNUM,CAT) for k in [5,15,31,63,101]}}
    scores={}
    for n,m in regression_candidates().items():
        p=make_pipeline(prep(RNUM,CAT),m).fit(train,train[TARGET]);scores[n]=regression_metrics(val[TARGET],p.predict(val))
    win=min(scores,key=lambda k:(scores[k]['rmse'],k))
    r=make_pipeline(prep(RNUM,CAT),regression_candidates()[win]).fit(dev,dev[TARGET])
    cs={}
    for n,(m,num,cat) in classify_candidates().items():
        p=make_pipeline(prep(num,cat),m).fit(train,ys[0]);cs[n]=clf_metrics(ys[1],p.predict(val))
    cw=max(cs,key=lambda k:(cs[k]['macro_f1'],k))
    m,num,cat=classify_candidates()[cw]
    c=make_pipeline(prep(num,cat),m).fit(dev,ys[2])
    return {'rows':len(df),'train':len(tr),'validation':len(va),'test':len(te),'tier_thresholds':q.tolist(),'regression_validation':scores,'regression_selected':win,'regression_test':regression_metrics(test[TARGET],r.predict(test)),'regression_median_test':regression_metrics(test[TARGET],np.full(len(test),dev[TARGET].median())),'classification_validation':cs,'classification_selected':cw,'classification_test':clf_metrics(ys[3],c.predict(test)),'classification_majority_test':clf_metrics(ys[3],np.full(len(test),np.bincount(ys[2]).argmax()))}
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('csv',type=Path); a=ap.parse_args(); print(json.dumps(run(a.csv),indent=2))
