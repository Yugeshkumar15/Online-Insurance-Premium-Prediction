import pickle
import numpy as np
import pandas as pd

def load_model():
    return pickle.load(open("model.pkl", "rb"))

def predict_premium(age, smoker, sugar, bp, cholesterol, gender):
    model = load_model()
    data = pd.DataFrame([[age, smoker, sugar, bp, cholesterol, gender]], 
                        columns=['age', 'smoker', 'sugar', 'bp', 'cholesterol', 'gender'])
    return model.predict(data)[0]