# -*- coding: utf-8 -*-
"""
Created on Sat Sep 10 23:50:14 2022

@author: Arna
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torchvision
from torchvision import datasets, transforms, models
import time
import pandas as pd  # Import pandas for summary table

data_dir = 'trainP0.5'

def load_split_train_test(datadir, valid_size):
    train_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomAffine((-90, 90)),
        transforms.Resize(100),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    train_data = datasets.ImageFolder(datadir, transform=train_transforms)
    num_train = len(train_data)
    indices = list(range(num_train))
    split = int(np.floor(valid_size * num_train))
    np.random.shuffle(indices)

    train_idx, val_idx = indices[split:], indices[:split]
    train_sampler = torch.utils.data.SubsetRandomSampler(train_idx)
    val_sampler = torch.utils.data.SubsetRandomSampler(val_idx)

    trainloader = torch.utils.data.DataLoader(train_data, sampler=train_sampler, batch_size=50)
    valloader = torch.utils.data.DataLoader(train_data, sampler=val_sampler, batch_size=50)

    return trainloader, valloader, len(train_sampler), len(val_sampler)

trainloader, valloader, num_train, num_val = load_split_train_test(data_dir, 0.2)
class_names = trainloader.dataset.classes
print(class_names)
print("num_train = ", num_train)
print("num_val = ", num_val)

print("Model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", device)

# Load MobileNetV2 model
model = models.mobilenet_v2(pretrained=True).to(device)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, len(class_names)).to(device)

# Loss and optimizer
loss_fn = nn.CrossEntropyLoss()
learning_rate = 0.0001
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

# Define the lists to store the results of loss and accuracy
train_loss = []
val_loss = []
train_accuracy = []
val_accuracy = []
num_epochs = 50

# Training
for epoch in range(num_epochs):
    start = time.time()
    correct = 0
    iterations = 0
    iter_train_loss = 0.0

    model.train()

    for i, (inputs, labels) in enumerate(trainloader):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, labels)
        iter_train_loss += loss.item()
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        iterations += 1

    train_loss.append(iter_train_loss / iterations)
    train_accuracy.append(100 * correct / num_train)

    iter_val_loss = 0.0
    correct = 0
    iterations = 0

    model.eval()
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(valloader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = loss_fn(outputs, labels)
            iter_val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()

            iterations += 1

    val_loss.append(iter_val_loss / iterations)
    val_accuracy.append(100 * correct / num_val)
    stop = time.time()

    print('Epoch {}/{}, Training Loss: {:.3f}, Training Accuracy: {:.3f}%, Validation Loss: {:.3f}, Validation Acc: {:.3f}%, Time: {}s'
          .format(epoch + 1, num_epochs, train_loss[-1], train_accuracy[-1], val_loss[-1], val_accuracy[-1], stop - start))

# Create a summary DataFrame after training
results = pd.DataFrame({
    'Epoch': range(1, num_epochs + 1),
    'Training Loss': train_loss,
    'Validation Loss': val_loss,
    'Training Accuracy (%)': train_accuracy,
    'Validation Accuracy (%)': val_accuracy
})

# Display the summary table
print("\nSummary Table:")
print(results)

# Optionally, save the summary to a CSV file
results.to_csv('training_summary_MobileNetV2_0.1_P=0.5.csv', index=False)

# Save the model
torch.save(model.state_dict(), 'MobileNet0.1(0.5)_v2_v1.pth')

# Plot Loss
plt.figure(figsize=(10, 10))
plt.plot(train_loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# Plot Accuracy
plt.figure(figsize=(10, 10))
plt.plot(train_accuracy, label='Training Accuracy')
plt.plot(val_accuracy, label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.show()
