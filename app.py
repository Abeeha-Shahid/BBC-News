
import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import TreebankWordTokenizer
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))
tokenizer = TreebankWordTokenizer()
stemmer = PorterStemmer()

model = joblib.load('bbc_model.pkl')
tfidf = joblib.load('bbc_tfidf.pkl')

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = tokenizer.tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [stemmer.stem(w) for w in tokens]
    return ' '.join(tokens)

st.title("BBC News Classification")
st.write("Enter a news article to predict its category.")

news = st.text_area("Enter News Text")

if st.button("Predict Category"):
    if news.strip():
        clean_news = preprocess(news)
        news_vector = tfidf.transform([clean_news])
        prediction = model.predict(news_vector)
        st.success("Predicted Category: " + prediction[0])
    else:
        st.warning("Please enter some news text.")
