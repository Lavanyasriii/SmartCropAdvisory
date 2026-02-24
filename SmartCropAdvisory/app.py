from flask import Flask, render_template, request
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# ------------------------------
# Load Dataset & Train Model
# ------------------------------

data = pd.read_csv("Crop_recommendation.csv")

X = data.drop("label", axis=1)
y = data["label"]

model = RandomForestClassifier()
model.fit(X, y)

# ------------------------------
# Fertilizer Recommendation Data
# ------------------------------

fertilizer_data = {
    "rice": "Use Nitrogen-rich fertilizer like Urea.",
    "maize": "Use NPK 20-20-20 fertilizer.",
    "chickpea": "Use Phosphorus-rich fertilizer.",
    "kidneybeans": "Use Organic compost.",
    "pigeonpeas": "Use Phosphorus-rich fertilizer.",
    "mothbeans": "Use Balanced NPK fertilizer.",
    "mungbean": "Use Organic manure.",
    "blackgram": "Use Compost fertilizer.",
    "lentil": "Use Phosphate fertilizer.",
    "pomegranate": "Use Potassium-rich fertilizer.",
    "banana": "Use NPK 10-10-10 fertilizer.",
    "mango": "Use Organic compost and Potash.",
    "grapes": "Use Potassium fertilizer.",
    "watermelon": "Use Nitrogen fertilizer.",
    "muskmelon": "Use Balanced fertilizer.",
    "apple": "Use Potassium-rich fertilizer.",
    "orange": "Use NPK fertilizer.",
    "papaya": "Use Nitrogen fertilizer.",
    "coconut": "Use Organic manure.",
    "cotton": "Use NPK fertilizer.",
    "jute": "Use Nitrogen fertilizer.",
    "coffee": "Use Organic compost."
}

# ------------------------------
# WeatherAPI Function
# ------------------------------

def get_weather(city):
    api_key = "6d5bf5160b84455abd9132805262302"   # Your WeatherAPI key
    url = f"http://api.weatherapi.com/v1/current.json?key={api_key}&q={city}"

    try:
        response = requests.get(url).json()

        if "current" in response:
            temperature = response["current"]["temp_c"]
            humidity = response["current"]["humidity"]
            return temperature, humidity
        else:
            return None, None

    except:
        return None, None


# ------------------------------
# Routes
# ------------------------------

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None
    fertilizer = None
    error = None

    if request.method == "POST":

        city = request.form.get("city")

        if city:
            temperature, humidity = get_weather(city)

            if temperature is None or humidity is None:
                error = "Invalid city name or API issue. Please try again."
                return render_template("index.html", error=error)

        else:
            temperature = float(request.form["temperature"])
            humidity = float(request.form["humidity"])

        N = float(request.form["N"])
        P = float(request.form["P"])
        K = float(request.form["K"])
        ph = float(request.form["ph"])
        rainfall = float(request.form["rainfall"])

        values = [N, P, K, temperature, humidity, ph, rainfall]

        prediction_result = model.predict([values])
        probabilities = model.predict_proba([values])

        confidence = round(max(probabilities[0]) * 100, 2)
        prediction = prediction_result[0]

        fertilizer = fertilizer_data.get(
            prediction, "General NPK fertilizer recommended."
        )

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        fertilizer=fertilizer,
        error=error
    )


# ------------------------------
# Run App
# ------------------------------

if __name__ == "__main__":
    app.run(debug=True)