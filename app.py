import streamlit as st
import pickle
import re

# Load model and vectorizer
model = pickle.load(open("C:/Users/nagar/Project/sentiment_model.pkl", "rb"))
tfidf = pickle.load(open("C:/Users/nagar/Project/tfidf_vectorizer.pkl", "rb"))

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Prediction function
def predict_sentiment(text):
    text = clean_text(text)
    vec = tfidf.transform([text])
    prediction = model.predict(vec)[0]
    return prediction

# UI
st.title("📱 Product Review Sentiment Analyzer")

user_input = st.text_area("Enter your review:")

if st.button("Analyze Sentiment"):
    if user_input.strip() != "":
        result = predict_sentiment(user_input)
        st.success(f"Predicted Sentiment: {result}")
    else:
        st.warning("Please enter some text") 