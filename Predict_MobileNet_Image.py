import os
import torch
from torchvision import transforms, datasets, models
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Dataset directory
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
predict_load = torch.utils.data.DataLoader(dataset=predict_dataset, batch_size=8, shuffle=False, num_workers=0)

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
model_path = 'MobileNet0.1(0.2)_v2_v1.pth'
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
        plt.title(title, fontsize=8)
    plt.axis('off')

def predict_image_with_visualization():
    correct = 0
    total = 0
    all_labels = []
    all_predictions = []
    images_so_far = 0
    fig = plt.figure(figsize=(12, 12))

    with torch.no_grad():  # Disable gradient calculation
        for inputs, labels in predict_load:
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

            # Visualize the images with their predictions
            for j in range(inputs.size()[0]):
                images_so_far += 1
                ax = plt.subplot(4, 4, images_so_far)
                imshow(inputs.cpu().data[j], title=f'True: {label_names[labels[j]]}\nPred: {label_names[predicted[j]]}')
                if images_so_far == 16:  # Display 16 images per batch
                    plt.subplots_adjust(wspace=0.1, hspace=0.4)  # Adjust spacing between images
                    plt.show()
                    return all_labels, all_predictions

    plt.subplots_adjust(wspace=0.1, hspace=0.4)  # Adjust spacing between images
    plt.show()
    return all_labels, all_predictions

if __name__ == "__main__":
    all_labels, all_predictions = predict_image_with_visualization()

    # Calculate accuracy and other metrics
    accuracy1 = accuracy_score(all_labels, all_predictions)
    print('Accuracy: %f' % accuracy1)
    precision = precision_score(all_labels, all_predictions, average='weighted')
    print('Precision: %f' % precision)
    recall = recall_score(all_labels, all_predictions, average='weighted')
    print('Recall: %f' % recall)
    f1 = f1_score(all_labels, all_predictions, average='weighted')
    print('F1 score: %f' % f1)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_predictions, labels=range(len(label_names)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)

    print("\nConfusion Matrix:")
    print(cm)

    # Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(10, 10))
    disp.plot(ax=ax, cmap=plt.cm.Blues, xticks_rotation='vertical')
    plt.title("Confusion Matrix")
    plt.show()
