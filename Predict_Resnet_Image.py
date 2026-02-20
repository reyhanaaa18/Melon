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

# Create the data transform
transform_ori_predict = transforms.Compose([
    transforms.Resize((100, 100)),  # Fix: use tuple for exact H x W
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# Load the dataset
predict_dataset = datasets.ImageFolder(data_dir, transform=transform_ori_predict)
predict_load = torch.utils.data.DataLoader(dataset=predict_dataset, batch_size=8, shuffle=False, num_workers=0)

print("Classes: ")
label_names = predict_dataset.classes
print(predict_dataset.classes)
print("Test Data = ", len(predict_dataset))

# Load the model
print("Model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

from torchvision.models import ResNet18_Weights

weights = ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(label_names))
model = model.to(device)

# Load the trained weights
model_path = 'Resnet180.1(0.5)_v1.pth'
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file {model_path} does not exist")

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# Function to show images with predicted and true labels
def imshow(inp, title=None):
    """Imshow for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.5, 0.5, 0.5])
    std = np.array([0.5, 0.5, 0.5])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    if title is not None:
        plt.title(title)
    plt.axis('off')

def predict_image():
    correct = 0
    total = 0
    all_labels = []
    all_predictions = []

    # Create a dictionary to store image predictions
    image_results = {}

    # Create a figure to display images
    plt.figure(figsize=(12, 12))
    images_so_far = 0

    for i, (inputs, labels) in enumerate(predict_load):
        inputs, labels = inputs.to(device), labels.to(device)

        # Predict classes using images from the test set
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)

        predicted = predicted.cpu().numpy()
        labels = labels.cpu().numpy()

        total += labels.shape[0]
        correct += (predicted == labels).sum().item()
        all_labels.extend(labels)
        all_predictions.extend(predicted)

        # Store results in the dictionary
        for j in range(len(predicted)):
            image_path = predict_load.dataset.samples[i * predict_load.batch_size + j][0]
            true_label = label_names[labels[j]]
            predicted_label = label_names[predicted[j]]
            image_results[image_path] = (true_label, predicted_label)

            # Plot images with predictions and true labels
            images_so_far += 1
            plt.subplot(3, 3, images_so_far)
            imshow(inputs.cpu().data[j], title=f'True: {true_label}\nPred: {predicted_label}')
            if images_so_far == 9:  # Limit the display to 9 images
                break

    plt.subplots_adjust(wspace=0.5, hspace=0.5)
    plt.show()

    accuracy = 100 * correct / total

    arr = confusion_matrix(all_labels, all_predictions)
    class_names = predict_dataset.classes
    print(class_names)
    df_cm = pd.DataFrame(arr, index=class_names, columns=class_names)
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

    # Print the results for each image
    print("\nPredictions for each image:")
    for image_path, (true_label, predicted_label) in image_results.items():
        print(f"Image: {image_path}, True Label: {true_label}, Predicted Label: {predicted_label}")

    return accuracy

if __name__ == "__main__":
    cuda_avail = torch.cuda.is_available()
    accuracy = predict_image()
    print('Accuracy =', accuracy)
