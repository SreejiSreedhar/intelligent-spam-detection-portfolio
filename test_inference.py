import pytest
from inference import load_model,classify,explain
@pytest.fixture(scope='module')
def model(): return load_model()
@pytest.mark.parametrize('text',['Claim your free prize now!','See you at lunch tomorrow.'])
def test_score(model,text):
    r=classify(model,text); assert 0<=r['score']<=1; assert r['label'] in ('Spam','Ham'); assert r==classify(model,text)
@pytest.mark.parametrize('text',['','   ',None,'a'*2001])
def test_invalid(model,text):
    with pytest.raises(ValueError): classify(model,text)
def test_threshold(model):
    text='Claim a free prize'; assert classify(model,text,.1)['score']==classify(model,text,.9)['score']
def test_explanation(model):
    assert len(explain(model,'free prize'))<=10

from privacy import sanitize
import re

def test_masking():
    text=sanitize('Contact example@example.com or +44 7700 900123 at https://example.com/a; code ABC123')
    assert all(t in text for t in ['emailtoken','phonetoken','urltoken','numbertoken'])
    assert not re.search(r'\d|@|example',text)

def test_vocabulary(model):
    assert not any(re.search(r'\d|@',v) for v in model.named_steps['tfidf'].vocabulary_)

def test_consistent_masking(model):
    assert classify(model,'Call 07700900123 now') == classify(model,'Call 07700900456 now')
