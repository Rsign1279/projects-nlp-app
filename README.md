# BBC News Classifier (Projects copy)

BBC news classification notebook and Streamlit app.

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Rsign1279/projects-nlp-app.git
cd projects-nlp-app
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run AppNLPcopy.py
jupyter notebook NLP.ipynb
```

## Notes

- `NLP_Model.h5` is a Python pickle. Only load pickle files you trust.

The saved model was created with scikit-learn 1.6.1, so use that version to load it.

## Files

- `AppNLPcopy.py`
- `NLP.ipynb`
- `NLP_Model.h5`
- `README.md`
- `bbc_news.csv`
- `requirements.txt`
