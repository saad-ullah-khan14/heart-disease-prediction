from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Load dataset
data = pd.read_csv('heart_disease.csv')

x = data[['age','sex','chest_pain_type','blood_pressure',
          'cholesterol','blood_sugar',
          'max_heart_rate','exercise_angina']]
y = data['target']

# Train model
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    age = float(request.form['age'])
    sex = float(request.form['sex'])
    chest_pain = float(request.form['chest_pain'])   
    bp = float(request.form['blood_pressure'])
    chol = float(request.form['cholesterol'])
    sugar = float(request.form['blood_sugar'])
    max_hr = float(request.form['max_heart_rate'])
    angina = float(request.form['exercise_angina'])

    
    
    user_data = np.array([[age, sex, chest_pain, bp, chol, sugar, max_hr, angina]])

    prediction = model.predict(user_data)

    if prediction[0] == 1:
        result = "Heart Disease Detected"
    else:
        result = "No Heart Disease"

    return render_template('index.html', prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)