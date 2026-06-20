import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

def train_and_save_model(random_state=42):
    data = pd.read_csv("dataset.csv")
    X = data[['age', 'smoker', 'sugar', 'bp', 'cholesterol', 'gender']]
    y = data['premium']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    model = RandomForestRegressor(n_estimators=100, random_state=random_state)
    model.fit(X_train, y_train)

    pickle.dump(model, open("model.pkl", "wb"))
    return model

if __name__ == "__main__":
    train_and_save_model()
    print("✅ Model trained & saved!")