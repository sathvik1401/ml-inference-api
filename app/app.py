from flask import Flask, request, jsonify
from PIL import Image
import torch
import torchvision.transforms as transforms
from model import load_model

app = Flask(__name__)
model = load_model()

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

@app.route("/")
def home():
    return "ML Inference API is Running!"

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    image = Image.open(file)

    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)

    return jsonify({"prediction": int(predicted)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
