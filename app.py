"""Task 6. Run: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st
from nlp_utils import preprocess

st.set_page_config(page_title='Topic Text Classifier',page_icon='📚')
st.title('Everyday Topic Text Classifier')
st.caption('Classifies text into Technology, Sports, Health, Travel, Finance, or Education.')
@st.cache_resource
def load(): return joblib.load('model.joblib')
model=load()
st.caption('Categories: '+', '.join(model.classes_))
text=st.text_area('Enter a sentence or short paragraph',height=150,placeholder='Example: The football team won the final match...')
if st.button('Predict category'):
    if not text.strip(): st.warning('Please enter some text first.')
    else:
        processed=preprocess(text)
        if not processed: st.warning('Please enter a little more meaningful text.')
        else:
            probs=model.predict_proba([processed])[0]
            st.success(f'Predicted category: {model.classes_[probs.argmax()]} ({probs.max():.1%})')
            st.bar_chart(pd.Series(probs,index=model.classes_).sort_values(ascending=False))
            st.write('Preprocessed text:',processed)
