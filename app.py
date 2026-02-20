import os
import torch
from flask import Flask, request, jsonify
from PIL import Image
import torchvision.transforms as transforms
from torchvision import models
import torch.nn as nn

app = Flask(melongrate)

# Koneksi ke database
def create_connection():
    connection = None
    try:
        connection = mysql.connector.connect(
            host='localhost',
            user='root',  # Ganti dengan username database Anda
            password='12345',  # Ganti dengan password database Anda
            database='melongratedb'  # Nama database Anda
        )
        if connection.is_connected():
            print("Connected to MySQL Database")
    except Error as e:
        print(f"The error '{e}' occurred")

    return connection

# Buat koneksi
db_connection = create_connection()

# Remainder of your code (model loading, predictions, routes, etc.)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define transformations (adjust as necessary for each model)
transform_cnn = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transform_resnet = transforms.Compose([
    transforms.Resize(100),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

transform_mobilenet = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Define the models directory
models_dir = 'melon'

# Load models
# CNN model
from BatchNetModel import BatchSimpleNet
model_cnn = BatchSimpleNet(num_classes=2)  # Adjust number of classes
model_cnn.load_state_dict(torch.load(os.path.join(models_dir, 'BatchSimplenet_v1.pth'), map_location=device))
model_cnn.eval()

# ResNet model
model_resnet = models.resnet18(pretrained=False)
num_ftrs = model_resnet.fc.in_features
model_resnet.fc = nn.Linear(num_ftrs, 2)  # Adjust number of classes
model_resnet.load_state_dict(torch.load(os.path.join(models_dir, 'Resnet18_v1.pth'), map_location=device))
model_resnet.eval()

# MobileNet model
model_mobilenet = models.mobilenet_v2(pretrained=False)
num_ftrs = model_mobilenet.classifier[1].in_features
model_mobilenet.classifier[1] = nn.Linear(num_ftrs, 2)  # Adjust number of classes
model_mobilenet.load_state_dict(torch.load(os.path.join(models_dir, 'MobileNet_v2_v1.pth'), map_location=device))
model_mobilenet.eval()

def predict(model, transform, image):
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
    return predicted.item()

@app.route('/predict/cnn', methods=['POST'])
def predict_cnn():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    image = Image.open(request.files['image'])
    prediction = predict(model_cnn, transform_cnn, image)
    return jsonify({'prediction': int(prediction)})

@app.route('/predict/resnet', methods=['POST'])
def predict_resnet():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    image = Image.open(request.files['image'])
    prediction = predict(model_resnet, transform_resnet, image)
    return jsonify({'prediction': int(prediction)})

@app.route('/predict/mobilenet', methods=['POST'])
def predict_mobilenet():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    image = Image.open(request.files['image'])
    prediction = predict(model_mobilenet, transform_mobilenet, image)
    return jsonify({'prediction': int(prediction)})

if melongrate == '__main__':
    app.run(debug=True)
