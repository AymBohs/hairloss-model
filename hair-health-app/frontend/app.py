"""Small server-rendered frontend that submits raw features to the model API."""
import os

import requests
from flask import Flask, render_template, request

app = Flask(__name__)
API_URL = os.getenv("MODEL_API_URL", "http://api:8000")


@app.route("/", methods=["GET", "POST"])
def index():
    fields = []
    result = None
    error = None
    values = request.form.to_dict()
    try:
        response = requests.get(f"{API_URL}/schema", timeout=4)
        response.raise_for_status()
        fields = response.json()["fields"]
    except requests.RequestException:
        error = "The prediction service is starting or unavailable. Try again in a moment."
    if request.method == "POST" and fields:
        payload = {}
        for field in fields:
            value = request.form.get(field["name"], "")
            if field["type"] == "number":
                try:
                    num = float(value) if value else None
                    if num is not None and field.get("step") == "1":
                        num = int(num)
                    payload[field["name"]] = num
                except ValueError:
                    error = f"{field['label']} must be a number."
                    break
            else:
                payload[field["name"]] = value
        if not error:
            try:
                response = requests.post(f"{API_URL}/predict", json={"features": payload}, timeout=15)
                if response.ok:
                    result = response.json()
                else:
                    detail = response.json().get("detail", "Prediction failed.")
                    error = detail if isinstance(detail, str) else detail.get("message", "Please check the submitted values.")
            except requests.RequestException:
                error = "Could not reach the prediction service. Please try again."
    return render_template("index.html", fields=fields, result=result, error=error, values=values)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
