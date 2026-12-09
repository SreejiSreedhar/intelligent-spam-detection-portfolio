"""Train on the official UCI archive, not the modified research CSV."""
import argparse, json, re, unicodedata, zipfile
from pathlib import Path
import pandas as pd
from privacy import sanitize
import sklearn, joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
ROOT=Path(__file__).resolve().parent

def train(path):
    with zipfile.ZipFile(path) as z:
        lines=z.read('SMSSpamCollection').decode('utf-8').splitlines()
    df=pd.DataFrame([s.split('\t',1) for s in lines if '\t' in s],columns=['label','text'])
    df['text']=df.text.map(sanitize)
    df['key']=df.text.map(lambda s: re.sub(r'\W+','',unicodedata.normalize('NFKC',s).casefold()))
    df=df[df.key.ne('')]; df=df[df.groupby('key').label.transform('nunique').eq(1)].drop_duplicates('key')
    xtr,xte,ytr,yte=train_test_split(df.text,df.label.eq('spam').astype(int),test_size=.2,random_state=42,stratify=df.label)
    model=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=20000,strip_accents='unicode')),('classifier',LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42))])
    model.fit(xtr,ytr); p=model.predict_proba(xte)[:,1]; y=p>=.5
    metrics=dict(preprocessing='Contact and numeric token masking before deduplication and split',train_records=len(xtr),test_records=len(xte),threshold=.5,accuracy=accuracy_score(yte,y),precision=precision_score(yte,y),recall=recall_score(yte,y),f1=f1_score(yte,y),roc_auc=roc_auc_score(yte,p),confusion_matrix=confusion_matrix(yte,y).tolist(),sklearn_version=sklearn.__version__)
    joblib.dump(model,ROOT/'spam_model.joblib',compress=3); (ROOT/'deployment_metrics.json').write_text(json.dumps(metrics,indent=2)); print(metrics)
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('archive'); train(parser.parse_args().archive)
