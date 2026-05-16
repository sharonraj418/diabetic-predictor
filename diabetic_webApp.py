# -*- coding: utf-8 -*-
"""
Created on Sat May 16 19:01:08 2026

@author: sharo
"""

import numpy as np
import pandas as pd
import pickle
import streamlit as st
loaded_model=pickle.load(open('trained_model.sav','rb'))
def diabetic_prediction(test_row):
    
    

    columns = ['Pregnancies','Glucose','BloodPressure',
           'SkinThickness','Insulin','BMI',
           'DiabetesPedigreeFunction','Age']

    test_df = pd.DataFrame([test_row], columns=columns)

    p = loaded_model.predict(test_df)
    print(p)
    if (p[0]==0):
        return "person not diabetic"
    else:
        return "person diabetic"


def main():
    
    st.title("diabetic web app")
    Pregnancies = st.text_input('Number of pregnancies')
    Glucose=st.text_input("Glucose level")
    BloodPressure=st.text_input("BloodPressure")
    SkinThickness=st.text_input("SkinThickness")
    Insulin=st.text_input("Insulin")
    BMI=st.text_input("BMI")
    DiabetesPedigreeFunction=st.text_input("DiabetesPedigreeFunction")
    Age=st.text_input("Age")
    #Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome

      


    diagnosis=' '
    if st.button("diabtes test result"):
        
        diagnosis=diabetic_prediction([Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age])
    st.success(diagnosis)

if __name__=='__main__':
    main()
    
      
      