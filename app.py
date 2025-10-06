from flask import Flask, render_template_string, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor

app = Flask(__name__)

# Load HTML template from file
with open(r"index.html", "r", encoding="utf-8") as f:
    html_template = f.read()

# Load CSV files (assumes they are in the same folder)
delhi_data = pd.read_csv("Delhi.csv")
mumbai_data = pd.read_csv("Mumbai.csv")
chennai_data = pd.read_csv("Chennai.csv")
kolkata_data = pd.read_csv("Kolkata.csv")

# Add city labels
delhi_data['City'] = 'Delhi'
mumbai_data['City'] = 'Mumbai'
chennai_data['City'] = 'Chennai'
kolkata_data['City'] = 'Kolkata'

# Combine all data
df = pd.concat([delhi_data, mumbai_data, chennai_data, kolkata_data], ignore_index=True)

# Clean data
df.replace(9, np.nan, inplace=True)
df.fillna(df.mode().iloc[0], inplace=True)
df = pd.get_dummies(df, drop_first=True)

# Prepare training data
X = df.drop("Price", axis=1)
y = df["Price"]

X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = GradientBoostingRegressor()
model.fit(X_train, y_train)

@app.route("/", methods=["GET"])
def index():
    return render_template_string(html_template)

@app.route("/predict", methods=["POST"])
def predict():
    form = request.form
    city = form.get("city")

    user_input = {
        "Area": float(form.get("area")),
        "No. of Bedrooms": int(form.get("bedrooms")),
        "24X7Security": int(form.get("security")),
        "PowerBackup": int(form.get("power_backup")),
        "CarParking": int(form.get("car_parking")),
        "WashingMachine": int(form.get("washing_machine")),
        "Gasconnection": int(form.get("gas_connection")),
        "AC": int(form.get("ac")),
        "Wifi": int(form.get("wifi")),
        "LiftAvailable": int(form.get("lift")),
        f"City_{city}": 1
    }

    # Add missing columns with 0
    for col in X_train.columns:
        if col not in user_input:
            user_input[col] = 0

    input_df = pd.DataFrame([user_input])
    input_df = input_df[X_train.columns]

    predicted_price = model.predict(input_df)[0]
    predicted_price = f"{predicted_price:,.2f}"

    return render_template_string(html_template, predicted_price=predicted_price)

if __name__ == "__main__":
    app.run(debug=True)
