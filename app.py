import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("model.pkl","rb"))

st.title("Titanic Survival Prediction")

pclass = st.selectbox("Passenger Class",[1,2,3])

sex = st.selectbox("Gender",["Male","Female"])

age = st.number_input("Age")

sibsp = st.number_input("Siblings/Spouse")

parch = st.number_input("Parents/Children")

fare = st.number_input("Fare")

embarked = st.selectbox(
    "Embarked",
    ["Southampton","Cherbourg","Queenstown"]
)

sex = 0 if sex=="Male" else 1

if embarked=="Southampton":
    embarked=0
elif embarked=="Cherbourg":
    embarked=1
else:
    embarked=2

if st.button("Predict"):

    data = np.array([
        [pclass,sex,age,sibsp,parch,fare,embarked]
    ])

    prediction = model.predict(data)

    if prediction[0]==1:
        st.success("Passenger Survived")
    else:
        st.error("Passenger Did Not Survive")
