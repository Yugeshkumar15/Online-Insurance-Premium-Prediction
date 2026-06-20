import pandas as pd
import random

data = []

names = ["Arun", "Ravi", "Meena", "Sita", "John", "Kumar", "Anu", "Raj", "Priya", "Vijay"]

for i in range(250):
    name = random.choice(names) + str(i)
    age = random.randint(18, 65)
    smoker = random.choice([0, 1])
    sugar = random.randint(80, 180)
    bp = random.randint(100, 180)
    cholesterol = random.randint(150, 300)
    gender = random.choice([0, 1])

    # Premium formula (logic)
    premium = (
        age * 50 +
        smoker * 2000 +
        (sugar - 80) * 10 +
        (bp - 100) * 5 +
        (cholesterol - 150) * 3 +
        random.randint(-500, 500)
    )

    data.append([name, age, smoker, sugar, bp, cholesterol, gender, premium])

df = pd.DataFrame(data, columns=[
    "name", "age", "smoker", "sugar", "bp", "cholesterol", "gender", "premium"
])

df.to_csv("dataset.csv", index=False)

print("✅ dataset.csv created with 250 rows")