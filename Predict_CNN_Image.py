import os
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from BatchNetModel import BatchSimpleNet  # Ensure BatchSimpleNet is defined in BatchNetModel
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import seaborn as sns

data_dir = 'test'  # Pastikan folder 'test' ada

# Create transformations
transform_ori_predict = transforms.Compose([
    transforms.Resize((100, 100)),  # Adjust if necessary
    transforms.ToTensor(),
    # Normalize for RGB images (mean & std for 3 channels)
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # Adjust normalization for 3 channels
])

# Load dataset
predict_dataset = datasets.ImageFolder(data_dir, transform=transform_ori_predict)

print("Dataset Loaded: ", predict_dataset)

predict_load = torch.utils.data.DataLoader(dataset=predict_dataset, batch_size=8, shuffle=False, num_workers=0)

print("Classes: ")
label_names = predict_dataset.classes
print(label_names)
print("Test Data = ", len(predict_dataset))

# Load model
print("Loading Model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Inisialisasi model dengan jumlah kelas yang sesuai
model = BatchSimpleNet(num_classes=len(label_names)).to(device)

# Load the model state
model_path = 'BatchSimplenet0.1(0.2)_v1.pth'
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file {model_path} does not exist")

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

def imshow(inp, title=None):
    """Imshow for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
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
    images_so_far = 0

    with torch.no_grad():  # Disable gradient calculation for inference
        for inputs, labels in predict_load:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            predicted = predicted.cpu().numpy()
            labels = labels.cpu().numpy()

            total += labels.shape[0]
            correct += (predicted == labels).sum().item()

            all_labels.extend(labels)
            all_predictions.extend(predicted)

            # Plot the images with their true and predicted labels
            for i in range(inputs.size()[0]):
                images_so_far += 1
                plt.subplot(2, 4, images_so_far)  # Adjust grid size based on batch size
                imshow(inputs.cpu().data[i], title=f'True: {label_names[labels[i]]}\nPred: {label_names[predicted[i]]}')
                if images_so_far == 8:  # Display up to 8 images per batch
                    plt.subplots_adjust(wspace=0.5, hspace=0.8)
                    plt.show()
                    images_so_far = 0  # Reset for the next batch

    accuracy = 100 * correct / total
    print('Labels:', all_labels, 'Predictions:', all_predictions)

    # Generate confusion matrix
    arr = confusion_matrix(all_labels, all_predictions)
    df_cm = pd.DataFrame(arr, index=label_names, columns=label_names)
    plt.figure(figsize=(9, 6))
    sns.heatmap(df_cm, annot=True, fmt="d", cmap='BuGn')
    plt.xlabel("Prediction")
    plt.ylabel("Label")
    plt.show()

    # Calculate metrics
    accuracy1 = accuracy_score(all_labels, all_predictions)
    print('Accuracy: %f' % accuracy1)

    precision = precision_score(all_labels, all_predictions, average='macro')
    print('Precision: %f' % precision)

    recall = recall_score(all_labels, all_predictions, average='macro')
    print('Recall: %f' % recall)

    f1 = f1_score(all_labels, all_predictions, average='macro')
    print('F1 score: %f' % f1)

    return accuracy1

if __name__ == "__main__":
    accuracy = predict_image()
    print('Final Accuracy =', accuracy)
