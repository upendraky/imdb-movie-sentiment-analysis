# IMDb Movie Review Sentiment Analysis

An end-to-end Natural Language Processing (NLP) and Machine Learning project that classifies IMDb movie reviews as **Positive** or **Negative**.

The project uses TF-IDF for text feature extraction and Logistic Regression for sentiment classification. It includes a FastAPI backend for predictions and a Streamlit dashboard for interactive analysis.

## Project Demo

The application allows users to:
- Enter their own movie reviews.
- Select sample reviews for testing.
- Get Positive or Negative sentiment predictions.
- View model confidence and sentiment probabilities.
- Review recent predictions during the current session.

## Model Performance

Evaluated on a held-out test set of 10,000 reviews.

| Metric | Result |
|---|---:|
| Accuracy | 90% |
| ROC-AUC | 0.9627 |
| Dataset size | 50,000 reviews |
| Training/test split | 80% / 20% |
| Feature extraction | TF-IDF |
| Classification algorithm | Logistic Regression |

*These are the results from the current trained model. Results may vary if the model is retrained.*

## Tech Stack

- **Language:** Python
- **Machine Learning:** Scikit-learn
- **NLP:** NLTK
- **Feature Extraction:** TF-IDF
- **Model:** Logistic Regression
- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Model Serialization:** Joblib

## Project Architecture

```text
IMDb Movie Reviews
        |
        v
Text Preprocessing
        |
        v
TF-IDF Vectorization
        |
        v
Logistic Regression
        |
        v
Sentiment Prediction
   Positive / Negative
        |
        v
FastAPI Backend
        |
        v
Streamlit Dashboard
        |
        v
Prediction & Visualization
```

## Project Structure

```text
imdb-movie-sentiment-analysis/
│
├── data/
│   └── raw/
│       └── IMDB Dataset.csv
│
├── models/
│   ├── tfidf_vectorizer.pkl
│   └── sentiment_lr_model.pkl
│
├── notebooks/
│   ├── 01_eda_and_baseline1.ipynb
│   └── 02_model_tuning.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
│
├── app_api.py
├── app_ui.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/imdb-movie-sentiment-analysis.git

cd imdb-movie-sentiment-analysis
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

Activate it on macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Place the IMDb dataset at:

```text
data/raw/IMDB Dataset.csv
```

The CSV should contain the columns:

- `review`
- `sentiment`

### 5. Train the model (optional)

If the trained model files are not included in the repository, run:

```bash
python src/train.py
```

This generates:

```text
models/tfidf_vectorizer.pkl
models/sentiment_lr_model.pkl
```

## Run the Application

The application requires two terminals.

### Terminal 1: Start FastAPI

```bash
uvicorn app_api:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Health check:

```text
http://127.0.0.1:8000/health
```

### Terminal 2: Start Streamlit

```bash
streamlit run app_ui.py
```

Open the application:

```text
http://localhost:8501
```

## API Endpoint

### POST `/predict`

Example request:

```json
{
  "review": "This movie was amazing. The acting and story were excellent."
}
```

The API returns:

```json
{
  "sentiment": "Positive",
  "confidence": 0.95,
  "probability_positive": 0.95
}
```

*Example response format and illustrative values.*

## Text Preprocessing

The preprocessing pipeline includes:

1. Removing HTML tags.
2. Removing URLs.
3. Converting text to lowercase.
4. Removing special characters.
5. Tokenization.
6. Stopword removal while preserving negation words.
7. WordNet lemmatization.

## Future Improvements

- Experiment with advanced models such as Linear SVM and deep learning.
- Add model comparison and hyperparameter optimization.
- Improve probability calibration.
- Deploy the application to a cloud platform.
- Add persistent prediction history.
- Support batch review analysis.

## Author

**Upendra Kumar Yadav**

B.Tech Computer Science Engineering

GitHub: https://github.com/YOUR_USERNAME

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.

