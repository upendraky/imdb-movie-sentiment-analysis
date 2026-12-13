import joblib
from preprocess import clean_text

vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
model = joblib.load('models/sentiment_lr_model.pkl')

def predict_sentiment(review_text: str):
    cleaned = clean_text(review_text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][pred]
    
    sentiment = "Positive" if pred == 1 else "Negative"
    return {"sentiment": sentiment, "confidence": round(float(prob), 4)}

if __name__ == "__main__":
    sample = "The cinematography was stunning, but the pacing dragged in the second half."
    print(predict_sentiment(sample))