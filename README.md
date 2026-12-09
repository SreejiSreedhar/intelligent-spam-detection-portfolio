# Intelligent Spam Detection Using NLP

Educational NLP project extending an original TF-IDF and logistic regression implementation through linguistic analysis, traditional machine learning, BiLSTM, DistilBERT fine-tuning, threshold optimisation and robustness evaluation.

## Live Application

[Launch Intelligent Spam Detection Explorer](https://intelligent-spam-detection-explorer.streamlit.app/)

An interactive NLP research application featuring text analysis, machine learning, transformer model evaluation, threshold simulation, live spam classification and explainable AI.

The live application uses a lightweight TF-IDF and logistic regression model trained on the official UCI SMS Spam Collection, separate from the original DistilBERT research model.

For educational purposes only. Do not submit confidential or personal messages.


## Dataset Source and Acknowledgements

- **Dataset:** Spam Message Classification Dataset
- **Dataset file:** `mail_data.csv`
- **Original records:** 5,572
- **Records after cleaning:** 5,156
- **Classes:** Ham and Spam
- **Likely original dataset:** UCI SMS Spam Collection
- **Reference:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Licence:** The exact provenance and licence of the supplied dataset have not been independently verified.

This educational NLP project extends an original spam classification exercise through AI-assisted development, text preprocessing, linguistic feature engineering, statistical analysis, traditional machine learning, deep learning and transformer-based classification.

The original dataset, individual source messages and original research model weights are not redistributed in this repository. A separate lightweight fitted model is included for live inference. Example messages included in the exported reports are synthetic.

## Workflow

- 5,572 original messages; 5,156 after duplicate cleaning.
- Stratified training/validation/test split: 3,609 / 773 / 774.
- SQL, statistical analysis, word and character n-grams, stemming and lemmatisation.
- Cross-validation, hyperparameter tuning, hybrid linguistic features, BiLSTM and transformer fine-tuning.
- Validation-based model selection and threshold selection; held-out test evaluation, token occlusion and synthetic robustness tests.

## Results

Selected model: DistilBERT. Test threshold: 0.15.

| Metric | Test result |
|---|---:|
| Accuracy | 98.19% |
| Spam precision | 91.84% |
| Spam recall | 93.75% |
| Spam F1 | 92.78% |
| ROC-AUC | 0.9896 |
| Average precision | 0.9738 |

The validation precision target of 95% was not met on test data. Compared with threshold 0.50, threshold 0.15 detected one additional spam message but added three false positives.

![Confusion matrix](confusion_matrix.png)

![Validation comparison](validation_model_comparison.png)

## Reproduction

Open the notebook in Google Colab, install dependencies using its setup cell, supply an authorised copy of `mail_data.csv` in `/content/`, and run cells in order. A GPU is recommended. Dependencies other than the pinned Hugging Face packages are not fully locked; reproducibility across environments is not guaranteed. Notebook outputs are cleared; exported reports are included at repository root.

## Limitations and Responsible Use

- The dataset is relatively small and exhibits class imbalance.
- Near-duplicate messages may remain despite exact duplicate removal.
- The dataset primarily resembles SMS messages rather than modern email communications.
- The selected classification threshold did not achieve the target precision of 95% on the held-out test set.
- Model performance has not been validated against contemporary spam campaigns or external datasets.
- Robustness evaluation uses a limited set of synthetic examples.
- The system is an educational prototype rather than a production-ready spam filtering solution.
- The exact provenance and licensing conditions of the supplied dataset remain unverified. Its similarity to the UCI SMS Spam Collection does not establish that the datasets are identical.

## Live deployment (separate model)

The deployment uses word unigram/bigram TF-IDF and class-weighted logistic regression trained on the official UCI SMS Spam Collection (Almeida and Hidalgo, 2011, DOI https://doi.org/10.24432/C5CC84; listed licence https://creativecommons.org/licenses/by/4.0/). The original modified research CSV is not used for this training. Its exact provenance remains unverified. Email addresses, common URL patterns, phone-like sequences and numeric tokens are masked before training and inference. Normalised duplicate groups are removed before a stratified 80/20 split; conflicting labels are excluded. The fixed threshold is 0.5. See `deployment_metrics.json` for the separate holdout results. The original DistilBERT weights are not distributed; the lightweight fitted artifact is included and contains learned vocabulary and coefficients, not raw messages. Vocabulary may retain corpus-derived words, including names or other identifying terms; masking is not complete anonymisation. Scores are not calibrated; use fictional examples only. This is not a production filter.

The privacy-enhanced model is evaluated on a new split after sanitised deduplication; its results are not directly comparable to the previous deployment.

Run `pip install -r requirements.txt` and `streamlit run app.py`. Python 3.11 recommended. To reproduce the deployment model, download the official UCI ZIP and run `python train_model.py path/to/archive.zip`. Run tests with `pip install -r requirements-dev.txt` and `python -m pytest -q`. Only load trusted model artifacts. Original notebook dependencies are in `requirements-notebook.txt`.
