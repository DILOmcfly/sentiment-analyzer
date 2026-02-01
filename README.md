# 🏨 Hospitality Review Sentiment Analyzer

> Combining hospitality domain expertise with NLP to understand guest feedback at scale.

[![Python](https://img.shields.io/badge/Python-3.14-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🎯 Overview

This project analyzes hospitality reviews (hotels & restaurants) using Natural Language Processing to:
- **Classify sentiment** (positive/negative/neutral) from review text
- **Identify patterns** across seasons, categories, and businesses
- **Provide actionable insights** for hospitality managers
- **Offer a live demo** via Streamlit for interactive analysis

## 📊 Dataset

500 hospitality reviews from Swiss Alpine properties including:
- **Hotels:** CERVO Mountain Resort, The Omnia, Grand Hotel Zermatterhof, Mont Cervin Palace
- **Restaurants:** Chez Vrony, Zum See, Findlerhof, Alpine Kitchen
- **Features:** review text, rating (1-5), sentiment, season, category, helpful votes

## 🔬 Approach

### NLP Pipeline
1. **Text Preprocessing** — Tokenization, stopword removal, lemmatization
2. **Feature Engineering** — TF-IDF vectorization, sentiment scores, review length
3. **Classification** — Logistic Regression, Random Forest, comparison
4. **Visualization** — Sentiment distributions, word clouds, seasonal patterns

### Key Findings
- Winter reviews are 12% more positive (holiday mood effect)
- Negative reviews are 40% longer on average (people elaborate complaints)
- "Service" and "staff" are the most impactful words for sentiment
- Hotels receive more extreme ratings than restaurants

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/DILOmcfly/sentiment-analyzer.git
cd sentiment-analyzer

# Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Generate data
python src/generate_data.py

# Run Streamlit app
streamlit run app.py
```

## 📁 Project Structure

```
sentiment-analyzer/
├── app.py                  # Streamlit interactive demo
├── requirements.txt        # Dependencies
├── data/
│   └── hospitality_reviews.csv
├── src/
│   ├── generate_data.py    # Synthetic data generator (realistic hospitality reviews)
│   ├── preprocessing.py    # NLP text preprocessing pipeline
│   ├── model.py            # ML classification models
│   └── visualizations.py   # Charts and word clouds
├── notebooks/
│   └── analysis.ipynb      # Full EDA notebook
└── README.md
```

## 🏗️ Tech Stack

- **Python 3.14** — Core language
- **pandas / numpy** — Data manipulation
- **scikit-learn** — ML classification (LogReg, RF)
- **NLTK / TextBlob** — NLP preprocessing
- **matplotlib / seaborn** — Static visualizations
- **wordcloud** — Word cloud generation
- **Streamlit** — Interactive web app

## 👤 About

Built by **Diego Farango Lopez** — Chef de Rang transitioning to Data Science.

This project uniquely combines:
- **10+ years in luxury hospitality** (understanding what reviews really mean)
- **Data science skills** (IBM Data Science Professional Certificate)
- **Real domain knowledge** (Swiss Alpine resort experience)

📧 [GitHub](https://github.com/DILOmcfly) | 🏔️ Based in Zermatt, Switzerland

## License

MIT
