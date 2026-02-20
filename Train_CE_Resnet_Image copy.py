# -*- coding: utf-8 -*-
"""
Created on Sat Sep 10 23:50:14 2022

@author: Arna
"""

data_dir = 'train'
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torchvision
from torchvision import datasets, transforms, models
from torch.autograd import Variable
import time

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
    from torch.utils.data.sampler import SubsetRandomSampler
    train_idx, val_idx = indices[split:], indices[:split]
    train_sampler = SubsetRandomSampler(train_idx)
    val_sampler = SubsetRandomSampler(val_idx)
    
    trainloader = torch.utils.data.DataLoader(train_data, sampler=train_sampler, batch_size=50)
    valloader = torch.utils.data.DataLoader(train_data, sampler=val_sampler, batch_size=50)
    return trainloader, valloader, len(train_sampler), len(val_sampler)

trainloader, valloader, num_train, num_val = load_split_train_test(data_dir, .2)
class_names = trainloader.dataset.classes
print(class_names)
print("num_train = ", num_train)
print("num_val = ", num_val)

print("Model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", device)

model = models.resnet18(pretrained=True).to(device)
num_ftrs = model.fc.in_features

# Set jumlah kelas sesuai dengan jumlah kelas dalam dataset Anda
num_classes = len(class_names)  # Jumlah kelas
model.fc = nn.Linear(num_ftrs, num_classes)  # Ganti dengan jumlah kelas yang benar
model = model.to(device)

# Loss and optimizer
loss_fn = nn.CrossEntropyLoss()  
learning_rate = 0.0001
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-05)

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
    
    model.train()  # Set model to training mode
    
    for inputs, labels in trainloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()  # Clear gradients
        outputs = model(inputs)  
        loss = loss_fn(outputs, labels) 
        iter_train_loss += loss.item()  # Accumulate the loss
        loss.backward()  # Backpropagation 
        optimizer.step()  # Update the weights
        
        # Record correct predictions
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        iterations += 1

    # Record the training loss and accuracy
    train_loss.append(iter_train_loss / iterations)
    train_accuracy.append((100 * correct / num_train))
    
    # Validation
    iter_val_loss = 0.0
    correct = 0
    iterations = 0

    model.eval()  # Set model to evaluation mode
    with torch.no_grad():
        for inputs, labels in valloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)     
            loss = loss_fn(outputs, labels)  # Calculate the loss
            iter_val_loss += loss.item()

            # Record correct predictions
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            iterations += 1

    # Record validation loss and accuracy
    val_loss.append(iter_val_loss / iterations)
    val_accuracy.append((100 * correct / num_val))
    stop = time.time()
    
    print('Epoch {}/{}, Training Loss: {:.3f}, Training Accuracy: {:.3f}%, Validation Loss: {:.3f}, Validation Acc: {:.3f}%, Time: {:.2f}s'
          .format(epoch+1, num_epochs, train_loss[-1], train_accuracy[-1], val_loss[-1], val_accuracy[-1], stop-start))

# Save the model
torch.save(model.state_dict(), 'Resnet18_v1.pth')

# Loss
plt.figure(figsize=(10, 10))
plt.plot(train_loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.legend()
plt.show()

# Accuracy
plt.figure(figsize=(10, 10))
plt.plot(train_accuracy, label='Training Accuracy')
plt.plot(val_accuracy, label='Validation Accuracy')
plt.legend()
plt.show()
