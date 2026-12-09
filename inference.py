"""Inference with a trusted, locally generated model artifact only."""
from pathlib import Path
import joblib
from privacy import sanitize

def load_model():
    return joblib.load(Path(__file__).resolve().parent/'spam_model.joblib')

def classify(model,text,threshold=.5):
    if not isinstance(text,str) or not text.strip() or len(text)>2000:
        raise ValueError('Enter 1–2000 characters of nonblank text.')
    if not 0 < threshold < 1:
        raise ValueError('Threshold must be between zero and one.')
    score=float(model.predict_proba([sanitize(text)])[0,1])
    return {'label':'Spam' if score>=threshold else 'Ham','score':score}

def explain(model,text):
    x=model.named_steps['tfidf'].transform([sanitize(text)]); names=model.named_steps['tfidf'].get_feature_names_out(); weights=model.named_steps['classifier'].coef_[0]
    return sorted([(str(names[i]),float(v*weights[i])) for i,v in zip(x.indices,x.data)],key=lambda a:abs(a[1]),reverse=True)[:10]
