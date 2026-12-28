"""Validation-first evaluation of FIFA video-game metadata (not scouting advice).

Run on authorized local CSV data or use --synthetic to test the full pipeline
without distributing real game records. Only aggregate metrics are emitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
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
SCHEMA=['Name',*CAT,*RNUM,TARGET]
TIERS=(0,1,2,3)

def canonical_name(value):
    """Conservative identity proxy: same NFKC/case/whitespace-normalized name."""
    if pd.isna(value):
        raise ValueError('Missing player name; group identity is required')
    name=' '.join(unicodedata.normalize('NFKC',str(value)).casefold().split())
    if not name:
        raise ValueError('Blank player name; group identity is required')
    return name

def clean_data(frame):
    missing=set(SCHEMA)-set(frame.columns)
    if missing:
        raise ValueError('Missing required schema: '+', '.join(sorted(missing)))
    df=frame.loc[:,SCHEMA].copy()
    df['Name']=df['Name'].map(canonical_name)
    for col in [*RNUM,TARGET]:
        values=pd.to_numeric(df[col],errors='coerce')
        df[col]=values.where(np.isfinite(values))
    if df[[RATING,TARGET]].isna().any().any() or (df[TARGET]<0).any() or not df[RATING].between(0,100).all():
        raise ValueError('Invalid targets: rating must be finite and 0–100; value must be finite and nonnegative')
    for col in CAT:
        df[col]=df[col].map(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else np.nan)
    df=df.drop_duplicates(ignore_index=True)
    if df.Name.nunique()<12:
        raise ValueError('At least 12 distinct normalized name groups are required')
    return df

def split_indices(df):
    names=df.Name.map(canonical_name)
    if names.nunique()<12:
        raise ValueError('At least 12 distinct normalized name groups are required')
    dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(df,groups=names))
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43).split(df.iloc[dev],groups=names.iloc[dev]))
    tr,va=dev[a],dev[b]
    if any(set(names.iloc[x])&set(names.iloc[y]) for x,y in [(tr,va),(tr,test),(va,test)]):
        raise RuntimeError('Group isolation invariant failed')
    if min(map(len,(tr,va,test)))<2:
        raise ValueError('Every partition must contain at least two records')
    return tr,va,test

def prep(num,cat):
    transforms=[]
    if num:
        transforms.append(('num',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler()),num))
    if cat:
        transforms.append(('cat',make_pipeline(SimpleImputer(strategy='most_frequent',keep_empty_features=True),OneHotEncoder(handle_unknown='ignore')),cat))
    return ColumnTransformer(transforms)

def regression_metrics(y,p):
    # R² is undefined when fewer than 2 values or a constant target.
    y=np.asarray(y)
    r2=None if len(y)<2 or np.ptp(y)==0 else float(r2_score(y,p))
    return dict(mae=float(mean_absolute_error(y,p)),rmse=float(root_mean_squared_error(y,p)),r2=r2)

def clf_metrics(y,p):
    # All four training-defined tiers count, including a missing holdout tier.
    return dict(accuracy=float(accuracy_score(y,p)),
                macro_f1=float(f1_score(y,p,labels=TIERS,average='macro',zero_division=0)))

def labels(x,q):
    return np.searchsorted(q,x,side='left')

def regression_candidates():
    return {'median':DummyRegressor(strategy='median'),'linear':LinearRegression(),
            **{f'ridge_{a}':Ridge(alpha=a) for a in [.1,1,10,100]},
            **{f'lasso_{a}':Lasso(alpha=a,max_iter=5000) for a in [.01,.1,1]}}

def classify_candidates(max_neighbors):
    return {'majority':(DummyClassifier(strategy='most_frequent'),CNUM,[]),
            'logistic':(LogisticRegression(max_iter=1000),CNUM,CAT),
            'gaussian_nb':(GaussianNB(),CNUM,[]),
            **{f'knn_{k}':(KNeighborsClassifier(n_neighbors=k,n_jobs=2),CNUM,CAT) for k in [5,15,31,63,101] if k<=max_neighbors}}

def run_dataframe(frame, *, source='authorized local dataset'):
    df=clean_data(frame)
    tr,va,te=split_indices(df)
    train,val,test=(df.iloc[i] for i in [tr,va,te]); dev=pd.concat([train,val])
    # Keep rating boundaries fixed from training; value and rating are never classifier inputs.
    q=np.quantile(train[RATING],[.25,.5,.75])
    if len(set(q))!=3:
        raise ValueError('Non-distinct training rating quartiles')
    ys=[labels(x[RATING].to_numpy(),q) for x in [train,val,dev,test]]
    if len(set(ys[0]))!=4:
        raise ValueError('Training rating boundaries must support all four tiers')
    scores={}
    for n,m in regression_candidates().items():
        p=make_pipeline(prep(RNUM,CAT),m).fit(train,train[TARGET]);scores[n]=regression_metrics(val[TARGET],p.predict(val))
    win=min(scores,key=lambda k:(scores[k]['rmse'],k))
    # Rank from validation only; refit winner and independently specified controls.
    r=make_pipeline(prep(RNUM,CAT),regression_candidates()[win]).fit(dev,dev[TARGET])
    cs={}
    for n,(m,num,cat) in classify_candidates(len(train)).items():
        p=make_pipeline(prep(num,cat),m).fit(train,ys[0]);cs[n]=clf_metrics(ys[1],p.predict(val))
    cw=min(cs,key=lambda k:(-cs[k]['macro_f1'],k))
    m,num,cat=classify_candidates(len(train))[cw]
    c=make_pipeline(prep(num,cat),m).fit(dev,ys[2])
    return {'source':source,'rows':len(df),'duplicates_removed':len(frame)-len(df),
            'train':len(tr),'validation':len(va),'test':len(te),
            'name_groups':{'all':df.Name.nunique(),'train':train.Name.nunique(),'validation':val.Name.nunique(),'test':test.Name.nunique()},
            'split_seeds':[42,43],'tier_thresholds':q.tolist(),
            'tier_counts':{part:np.bincount(y,minlength=4).tolist() for part,y in zip(('train','validation','development','test'),ys)},
            'regression_validation':scores,'regression_selected':win,
            'regression_test':regression_metrics(test[TARGET],r.predict(test)),
            'regression_median_test':regression_metrics(test[TARGET],np.full(len(test),dev[TARGET].median())),
            'classification_validation':cs,'classification_selected':cw,
            'classification_test':clf_metrics(ys[3],c.predict(test)),
            'classification_majority_test':clf_metrics(ys[3],np.full(len(test),np.bincount(ys[2],minlength=4).argmax()))}

def run(path):
    path=Path(path)
    report=run_dataframe(pd.read_csv(path))
    with path.open('rb') as f:
        report['input_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    return report

def synthetic_fixture(rows=240, seed=123):
    """Deterministic fictional numeric fixture. Does not reproduce real FIFA rows."""
    if rows<24:
        raise ValueError('Synthetic fixture requires at least 24 rows')
    rng=np.random.default_rng(seed)
    rating=rng.integers(45,96,rows)
    age=rng.integers(18,38,rows)
    return pd.DataFrame({
        'Name':[f'Fictional player {i}' for i in range(rows)],
        'Position':rng.choice(['GK','CB','CM','ST'],rows),
        'Country':rng.choice(['Fictional land A','Fictional land B','Fictional land C'],rows),
        'Team':rng.choice(['Fictional club 1','Fictional club 2','Fictional club 3'],rows),
        'Age':age,'Overall_Rating':rating,
        'Future Potential':np.minimum(99,rating+rng.integers(0,9,rows)),
        'Total_Stats Score':rating*22+rng.normal(0,95,rows),
        TARGET:np.maximum(0,((rating-40)/11)**2+rng.normal(0,2,rows)),
    })

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv',type=Path,nargs='?')
    ap.add_argument('--synthetic',action='store_true',help='Run only the fictional generated fixture')
    ap.add_argument('--output',type=Path,help='Write aggregate JSON alongside stdout')
    a=ap.parse_args()
    if bool(a.csv)==a.synthetic:
        ap.error('Supply exactly one authorized CSV path or --synthetic')
    # samefile also catches hard links and symbolic links to the input.
    if a.csv and a.output and a.csv.exists() and a.output.exists() and a.csv.samefile(a.output):
        ap.error('Choose a different output file to preserve the source CSV')
    report=run_dataframe(synthetic_fixture(),source='SYNTHETIC FIXTURE ONLY (fictional data, seed 123)') if a.synthetic else run(a.csv)
    content=json.dumps(report,indent=2,allow_nan=False)
    if a.output:
        a.output.write_text(content+'\n',encoding='utf-8')
    print(content)

if __name__=='__main__':
    main()
