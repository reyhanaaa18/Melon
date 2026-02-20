import os
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import seaborn as sns

from Train_CE_Swin_Image import SwinTransformer  # Sesuaikan nama file

# ==============================
# CONFIG
# ==============================
IMG_SIZE   = 96
data_dir   = 'test'
model_path = 'SwinTransformer0.1_v1.pth'

# ==============================
# TRANSFORM (harus sama dengan training)
# ==============================
transform_ori_predict = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# ==============================
# LOAD DATASET
# ==============================
predict_dataset = datasets.ImageFolder(data_dir, transform=transform_ori_predict)

print("Dataset Loaded:", predict_dataset)

predict_load = torch.utils.data.DataLoader(dataset=predict_dataset, batch_size=8, shuffle=False, num_workers=0)

print("Classes:")
label_names = predict_dataset.classes
print(label_names)
print("Test Data =", len(predict_dataset))

# ==============================
# LOAD MODEL
# ==============================
print("Loading Model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

model = SwinTransformer(
    img_size       = IMG_SIZE,
    patch_size     = 4,
    in_chans       = 3,
    num_classes    = len(label_names),
    embed_dim      = 96,
    depths         = [2, 2, 6, 2],
    num_heads      = [3, 6, 12, 24],
    window_size    = 6,
    mlp_ratio      = 4.,
    drop_rate      = 0.,
    attn_drop_rate = 0.,
    drop_path_rate = 0.
).to(device)

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file {model_path} does not exist")

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ==============================
# VISUALISASI HELPER
# ==============================
def imshow(inp, title=None):
    """Imshow for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    inp = inp * 0.5 + 0.5  # denormalize
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    if title is not None:
        plt.title(title)
    plt.axis('off')

# ==============================
# PREDICT
# ==============================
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
                plt.subplot(2, 4, images_so_far)  # Grid 2x4 untuk 8 gambar per batch
                imshow(inputs.cpu().data[i], title=f'True: {label_names[labels[i]]}\nPred: {label_names[predicted[i]]}')
                if images_so_far == 8:  # Tampilkan 8 gambar per batch
                    plt.subplots_adjust(wspace=0.5, hspace=0.8)
                    plt.show()
                    images_so_far = 0  # Reset untuk batch berikutnya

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