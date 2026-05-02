from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load files
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    news_text = request.form["news"]

    data = vectorizer.transform([news_text])
    result = model.predict(data)[0]

    if result == 1:
        prediction = "Real News"
    else:
        prediction = "Fake News"

    return render_template("result.html", prediction=prediction, news=news_text)

if __name__ == "__main__":
    app.run(debug=True)