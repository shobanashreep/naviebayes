import streamlit as st
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# Page config
st.set_page_config(page_title="Spam Email Classifier", layout="centered")
st.title("📧 Spam Email Classifier")

MODEL_FILE = "spam_model.pkl"

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("spam.csv")

df = load_data()

# Train and save model
def train_and_save_model():
    X_train, X_test, y_train, y_test = train_test_split(
        df.Message, df.Category, test_size=0.2, random_state=5
    )

    pipeline = Pipeline([
        ("vectorizer", CountVectorizer()),
        ("nb", MultinomialNB())
    ])

    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, MODEL_FILE)

    return pipeline, X_test, y_test

# Load model
def load_model():
    return joblib.load(MODEL_FILE)

# Load or train model
if not os.path.exists(MODEL_FILE):
    st.info("Training model for the first time...")
    model, X_test, y_test = train_and_save_model()
else:
    model = load_model()

# Dataset preview
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Model evaluation
if st.checkbox("Show Model Evaluation"):
    X_train, X_test, y_train, y_test = train_test_split(
        df.Message, df.Category, test_size=0.2, random_state=5
    )
    y_pred = model.predict(X_test)
    st.text(classification_report(y_test, y_pred))

# Prediction section
st.subheader("🔍 Test an Email")

email_input = st.text_area(
    "Enter an email message:",
    height=150,
    placeholder="Type or paste an email here..."
)

if st.button("Classify Email"):
    if email_input.strip() == "":
        st.warning("Please enter an email message.")
    else:
        prediction = model.predict([email_input])[0]

        if prediction.lower() == "spam":
            st.error("🚨 This email is SPAM")
        else:
            st.success("✅ This email is NOT spam")
