import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
import pickle

model = tf.keras.models.load_model('model.h5')

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

with open('onehot_encoder.pkl', 'rb') as file:
    ohe_encoder = pickle.load(file)

with open('gender_encoder.pkl', 'rb') as file:
    gender_encoder = pickle.load(file)

st.title("Customer Churn Prediction")

geography = st.selectbox('Geography', ohe_encoder.categories_[0])
gender = st.selectbox('Gender', gender_encoder.classes_)
age = st.number_input('Age', min_value=18, max_value=120)
balance = st.number_input('Balance', min_value=0.0)
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10, 1)
num_of_products = st.slider('Number of Products', 1, 4, 1)
has_cr_card = st.selectbox('Has Credit Card', ['Yes', 'No'])
is_active_member = st.selectbox('Is Active Member', ['Yes', 'No'])


input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [1 if has_cr_card == 'Yes' else 0],
    'IsActiveMember': [1 if is_active_member == 'Yes' else 0],
    'EstimatedSalary': [estimated_salary],
    'Gender': [gender_encoder.transform([gender])[0]]
})

geography_encoded = ohe_encoder.transform([[geography]]).toarray()
geography_encoded_df = pd.DataFrame(geography_encoded, columns=ohe_encoder.get_feature_names_out(['Geography']))

input_data = pd.concat([input_data.reset_index(drop=True), geography_encoded_df], axis=1)

input_data_scaled = scaler.transform(input_data.values)


prediction = model.predict(input_data_scaled)
churn_probability = prediction[0][0]

if churn_probability > 0.5:
    st.write('The customer is likely to churn.')
else:
    st.write('The customer is unlikely to churn.')