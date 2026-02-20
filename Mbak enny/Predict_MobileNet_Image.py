# -*- coding: utf-8 -*-
import os
import torch
from torchvision import transforms, datasets, models
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import seaborn as sns

data_dir = 'test'

# Ensure the path exists and contains the expected subdirectories
if not os.path.exists(data_dir):
    raise FileNotFoundError(f"Directory {data_dir} does not exist")

# Create the data transform (adjusted size to 224 for MobileNetV2)
transform_ori_predict = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),  # Ensure correct input size for MobileNetV2
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # Use ImageNet normalization
])

# Load the dataset
predict_dataset = datasets.ImageFolder(data_dir, transform=transform_ori_predict)
predict_load = torch.utils.data.DataLoader(dataset=predict_dataset, batch_size=32, shuffle=False, num_workers=0)  # Reduced batch size

print("Classes: ")
label_names = predict_dataset.classes
print(label_names)
print("Test Data = ", len(predict_dataset))

# Load the model
print("Model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Load MobileNetV2 model
model = models.mobilenet_v2(pretrained=True).to(device)
num_ftrs = model.classifier[1].in_features

# Modify the final fully connected layer to match the number of classes
model.classifier[1] = nn.Linear(num_ftrs, len(label_names)).to(device)

# Load the state dictionary
model_path = 'MobileNet_v2_v1.pth'
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file {model_path} does not exist")

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

def predict_image():
    correct = 0
    total = 0
    all_labels = []
    all_predictions = []
    images = []  # To store images and their predictions

    with torch.no_grad():  # Disable gradient calculation
        for inputs, labels in predict_load:
            inputs, labels = inputs.to(device), labels.to(device)

            # Predict classes using images from the test set
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            predicted = predicted.cpu().numpy()
            labels = labels.cpu().numpy()

            # Store images and their predictions
            images.extend(inputs.cpu().numpy())  # Storing the image tensors
            total += labels.shape[0]
            correct += (predicted == labels).sum().item()
            all_labels.extend(labels)
            all_predictions.extend(predicted)

    accuracy = 100 * correct / total

    # Print the predictions
    print("\nPredictions for each image:")
    for i in range(len(all_labels)):
        print(f"Image {i+1}: True Label = {label_names[all_labels[i]]}, Predicted Label = {label_names[all_predictions[i]]}")

    # Plot confusion matrix
    arr = confusion_matrix(all_labels, all_predictions)
    df_cm = pd.DataFrame(arr, index=label_names, columns=label_names)
    plt.figure(figsize=(9, 6))
    sns.heatmap(df_cm, annot=True, fmt="d", cmap='BuGn')
    plt.xlabel("Prediction")
    plt.ylabel("Label")
    plt.show()

    # Calculate and print metrics
    accuracy1 = accuracy_score(all_labels, all_predictions)
    print('Accuracy: %f' % accuracy1)
    precision = precision_score(all_labels, all_predictions, average='weighted')
    print('Precision: %f' % precision)
    recall = recall_score(all_labels, all_predictions, average='weighted')
    print('Recall: %f' % recall)
    f1 = f1_score(all_labels, all_predictions, average='weighted')
    print('F1 score: %f' % f1)

    return accuracy

if __name__ == "__main__":
    accuracy = predict_image()
    print('Accuracy =', accuracy)
