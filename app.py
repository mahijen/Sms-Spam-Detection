import streamlit as st
import pickle
import string
import nltk
import os
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords

ps = PorterStemmer()

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# ---------- LOAD MODEL ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

tfidf = pickle.load(open(os.path.join(BASE_DIR, 'vectorizer.pkl'), 'rb'))
model = pickle.load(open(os.path.join(BASE_DIR, 'model.pkl'), 'rb'))

# ---------- TEXT TRANSFORM ----------
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# ---------- UI ----------
st.title("Email / Spam Classifier")

input_sms = st.text_input("Enter a message to classify")

if st.button("Predict"):   # ✅ BUTTON ADDED
    if input_sms.strip() == "":
        st.warning("Please enter a message")
    else:
        transformed_text = transform_text(input_sms)

        vectorized_text = tfidf.transform([transformed_text])
        result = model.predict(vectorized_text)[0]

        if result == 0:
            st.success("Ham 🟢")
        else:
            st.error("Spam 🔴")