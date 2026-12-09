from pathlib import Path
import json
import pandas as pd
import streamlit as st
from inference import load_model,classify,explain
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Intelligent Spam Detection NLP',page_icon='✉️',layout='wide')
st.title('Intelligent Spam Detection NLP')
st.caption('Research explorer and lightweight SMS classification demo')
@st.cache_resource
def model(): return load_model()
def report(name): st.dataframe(pd.read_csv(ROOT/name),hide_index=True,use_container_width=True)
def image(name): st.image(str(ROOT/name))
page=st.sidebar.radio('Explore',['Overview','NLP Intelligence','Model Comparison','Model Performance','Threshold Simulator','Live Spam Detection','Explainable and Responsible AI'])
m=json.loads((ROOT/'deployment_metrics.json').read_text())
if page=='Overview':
    st.subheader('Original DistilBERT research'); report('final_evaluation.csv'); image('class_distribution.png')
    st.subheader('Separate deployed TF-IDF logistic regression'); st.write({k:round(m[k],4) for k in ['accuracy','precision','recall','f1','roc_auc']}); st.write('Official UCI SMS data with contact and numeric masking; different split and model. Not a direct comparison.')
elif page=='NLP Intelligence':
    image('linguistic_features.png'); report('representation_comparison.csv'); report('statistical_analysis.csv')
elif page=='Model Comparison':
    image('validation_model_comparison.png'); report('validation_model_comparison.csv'); image('bilstm_training.png')
elif page=='Model Performance':
    st.subheader('Original research'); image('confusion_matrix.png'); image('roc_curve.png'); image('precision_recall_curve.png'); st.subheader('Deployment holdout'); st.json(m)
elif page=='Threshold Simulator':
    st.caption('Original research validation threshold report; not live model performance.')
    df=pd.read_csv(ROOT/'threshold_analysis.csv'); t=st.slider('Research threshold',float(df.Threshold.min()),float(df.Threshold.max()),float(df.Threshold.iloc[0]),.01); st.dataframe(df.iloc[[(df.Threshold-t).abs().argmin()]],hide_index=True); image('threshold_tradeoff.png')
elif page=='Live Spam Detection':
    st.warning('Use fictional examples only. Do not enter personal messages, credentials or contact details. Hosting infrastructure may log activity.')
    example=st.selectbox('Example',['Custom fictional text','Congratulations! Claim your free prize now.','Can we meet for lunch tomorrow?']); text=st.text_area('Message',value='' if example=='Custom fictional text' else example,max_chars=2000); threshold=st.slider('Decision threshold',.05,.95,.5,.05)
    if st.button('Classify'):
        try:
            result=classify(model(),text,threshold); st.metric('Prediction',result['label']); st.metric('Model spam score',f"{result['score']:.1%}"); st.caption('Score is not a calibrated probability. Do not use for automatic blocking.'); st.dataframe(pd.DataFrame(explain(model(),text),columns=['Feature','Log-odds contribution']),hide_index=True)
        except ValueError as e: st.error(str(e))
else:
    st.write('Original research uses token occlusion; the deployed linear model uses feature contributions to log-odds. Neither proves causality.'); image('local_explanation.png'); st.write('Small historical SMS corpus, possible near duplicates, no modern email or external validation. False positives can hide legitimate messages. No intentional message persistence; hosting logs may exist. Contact details and numeric tokens are masked before vectorisation; this is not full anonymisation. Original modified dataset provenance remains uncertain.'); st.markdown('Deployment data: [UCI SMS Spam Collection](https://doi.org/10.24432/C5CC84), listed CC BY 4.0. Raw messages are not included.')
