from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("models/spam_model.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    message = ""
    error = None

    if request.method == "POST":

        message = request.form.get("message", "").strip()

        if not message:
            error = "Please enter a message."

        else:
            # Predict message
            result = model.predict([message])[0]

            # Calculate model probability
            probabilities = model.predict_proba([message])[0]
            confidence = round(float(max(probabilities)) * 100, 2)

            if result == 1:
                prediction = "Spam"
            else:
                prediction = "Not Spam"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        message=message,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)