import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import re

st.title("Fake News Detector")
st.write("Enter news text to check if it's fake or real")

# Sample training data
data = {
    'text': [
        'Scientists discover unicorns in mountains',
        'Stock market reaches record high today', 
        'Government hiding alien technology',
        'New vaccine shows promising results',
        'Time travel machine invented',
        'Earthquake strikes California coast',
        'Chocolate cures all diseases',
        'Climate change report released',
        'Fish walking on land found',
        'Medical breakthrough in cancer'
    ],
    'label': ['FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL']
}

# Create and train model
df = pd.DataFrame(data)
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['text'])
model = MultinomialNB()
model.fit(X, df['label'])

# User input
text_input = st.text_area("Enter news text:")

if st.button("Check if Fake or Real"):
    if text_input:
        # Process input
        text_vector = vectorizer.transform([text_input])
        prediction = model.predict(text_vector)[0]
        confidence = model.predict_proba(text_vector)[0].max()
        
        # Show result
        if prediction == 'FAKE':
            st.error(f"FAKE NEWS - {confidence:.1%} confidence")
        else:
            st.success(f"REAL NEWS - {confidence:.1%} confidence")
    else:
        st.warning("Please enter some text first")