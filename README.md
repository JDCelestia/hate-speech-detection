---
title: Hate Speech Detector
emoji: 🛡️
colorFrom: orange
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
---

# Hate Speech Detector

A student AI project (CBSE Class XII, Artificial Intelligence, Subject Code 843) that classifies
a piece of text as **hateful**, **offensive** or **neutral**, and suggests an action: flag it for
human review, show a warning, or report no issue. When the model is not confident, it sends the
text to a human instead of deciding on its own.

**Live demo:** _add your Hugging Face Space link here_

## Problem statement

_Write your own, refined after talking to users, e.g. "Student moderators of online school
communities are struggling to review abusive posts quickly because ..."_

## SDGs addressed

- SDG 16: Peace, Justice and Strong Institutions
- SDG 10: Reduced Inequalities
- SDG 3: Good Health and Well-being
- SDG 4: Quality Education

## How it works

1. **Clean the text** (`preprocess.py`): lowercase, remove links, @mentions and symbols.
2. **Vectorise** with TF-IDF (1-2 word n-grams).
3. **Train two models** (`train.py`): Logistic Regression and a simple neural network
   (one hidden layer). The one with the better macro-F1 score on a held-out test set is saved.
4. **Serve** the saved model through a Gradio web app (`app.py`) with a confidence score.
   Below the confidence cut-off the app says "Not sure" and recommends human review.

## Results

_Replace with the numbers from `results/report.txt`._

| Model | Accuracy | Macro-F1 | Hateful recall |
|---|---|---|---|
| Logistic Regression | | | |
| Neural Network | | | |

Also add: your confusion matrix, the 18-sentence test table, and your bias-check findings.

## Dataset

Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017). *Automated Hate Speech Detection and
the Problem of Offensive Language.* Proceedings of ICWSM.
Kaggle copy: https://www.kaggle.com/datasets/eldrich/hate-speech-offensive-tweets-by-davidson-et-al

The dataset contains real tweets with offensive and hateful language, so it is **not included in
this repository**. To retrain, download `labeled_data.csv` from the link above, place it in
`data/`, and keep the dataset's own licence and readme (`data/DATASET_LICENSE`,
`data/DATASET_README.md`).

## Run locally

```bash
git clone <your-repo-url>
cd hate-speech-detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# optional: retrain (needs data/labeled_data.csv)
python3 train.py | tee results/report.txt

python3 app.py        # open http://127.0.0.1:7860
```

## Project structure

```
data/         dataset licence and readme (CSV not committed)
models/       trained model (model.joblib)
results/      training report, screenshots, test tables
preprocess.py text cleaning shared by training and the app
train.py      trains and evaluates the models
app.py        Gradio interface
```

## Limitations and ethics

- Trained on tweets with noisy crowd-sourced labels; it can misjudge sarcasm, context,
  reclaimed words and some dialects of English.
- The hateful class is small in the training data, so it is the hardest class to detect.
- It is a prototype that **flags text for human review**. It must not be used to punish,
  ban or silence anyone automatically.
- Add your own bias-check findings here.

## Future scope

- More balanced and more diverse training data, including Hindi and Hinglish.
- A transformer-based model and a larger evaluation set.
- Pilot testing with a teacher-supervised moderation team.
