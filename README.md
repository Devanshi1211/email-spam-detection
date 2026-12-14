# Email Spam Detection

A clean, single-page Machine Learning web application built with **Streamlit** that classifies email and SMS messages as **Spam** or **Not Spam**.

## Overview

This project uses Natural Language Processing (NLP) preprocessing with **NLTK**, feature extraction via **TF-IDF Vectorization**, and a trained **Logistic Regression** classifier to detect spam messages in real time.

## Features

- Clean, modern single-page Streamlit interface
- Real-time Spam vs. Not Spam classification
- Complete text preprocessing pipeline (lowercasing, tokenization, alphanumeric filtering, stopword removal, and Porter stemming)
- Color-coded result cards for Spam and Not Spam predictions
- Ready for deployment on Streamlit Community Cloud

## Technologies Used

- **Python**
- **Streamlit** (Web UI)
- **NLTK** (Tokenization, Stopwords, PorterStemmer)
- **Scikit-learn** (TF-IDF Vectorizer & Logistic Regression)

## Project Structure

```text
email spam classification/
├── Spam_Notspam.py                  # Streamlit web application
├── model.pkl                        # Trained ML classification model
├── vectorizer.pkl                   # Fitted TF-IDF vectorizer
├── Email spam classification.ipynb  # Model training notebook
├── spam.csv                         # Dataset used for training
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Git ignore rules
└── README.md                        # Project documentation
```

## Installation

1. Clone the repository:
   ```bash
   git clone <your-github-repo-url>
   cd "email spam classification"
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

Start the Streamlit application locally:

```bash
python -m streamlit run Spam_Notspam.py
```

Or:

```bash
streamlit run Spam_Notspam.py
```

## Screenshots

> Add screenshots of your running Streamlit app here (for example, `screenshots/home.png` and `screenshots/prediction.png`) after deploying or running locally.

```markdown
![App Screenshot](screenshots/app.png)
```
