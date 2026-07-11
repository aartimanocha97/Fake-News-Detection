import streamlit as st
import joblib

vectorizer = joblib.load('vectorizer.jb')
model = joblib.load('lr_model.jb')

st.title("Fake News Detection App")
st.write("Enter the news text below to check if it's real or fake.")
         
new_input = st.text_area("News Text","")

if st.button("Predict"):
    if new_input.strip():
        transformed_input = vectorizer.transform([new_input])
        prediction = model.predict(transformed_input)

        if prediction[0] == 1:
            st.success("The news is Real.")
        else:
            st.error("The news is Fake.")
    else:
        st.warning("Please enter some text to predict.")