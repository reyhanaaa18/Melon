# -*- coding: utf-8 -*-
"""
Created on Tue Aug 20 12:51:22 2019

@author: Admin
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torchvision
from torchvision import datasets, transforms
# from NetModel import *
from BatchNetModel import *
from torch.autograd import Variable
import time
# from BatchNetModel import SimpleNet 


data_dir = 'train'

# def mean_std(loader):
#     sum, squared_sum, num_batches = 0,0,0
#     for data,_ in loader:
#         sum += torch.mean(data,dim=[0,2,3])
#         squared_sum += torch.mean(data**2,dim=[0,2,3])
#         num_batches += 1
#     mean = sum/num_batches
#     std = (squared_sum/num_batches - mean**2)**0.5
#     return mean, std

# transform1 = transforms.Compose([
#           transforms.Grayscale(),
#           transforms.Resize((100, 100)),
#           transforms.ToTensor()
#           ])
# train_set1 = datasets.ImageFolder(data_dir, transform=transform1) 
# trainloader1 = torch.utils.data.DataLoader(train_set1, batch_size=64, shuffle=True)

# train_data_size = len(train_set1) 
# print("Train size=",train_data_size)

# mean,std = mean_std(trainloader1)
# print(mean)
# print(std)

def load_split_train_test(datadir, valid_size):
    train_transforms = transforms.Compose([
                                    transforms.RandomHorizontalFlip(p=0.5),
                                    transforms.RandomVerticalFlip(p=0.5),
                                    transforms.RandomAffine((-90, 90)), 
                                    transforms.Resize(100),
                                    transforms.ToTensor(),                  #convert the image to a Tensor
                                    transforms.Normalize([0.5], [0.5])])
                                    # transforms.Normalize([0.4720], [0.1618])])
    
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

trainloader, valloader, num_train, num_val = load_split_train_test(data_dir, .2) #digunakan untuk memuat dan membagi dataset menjadi set pelatihan dan validasi. Beberapa transformasi diterapkan pada dataset pelatihan, seperti flipping, resizing, dan normalisasi.
class_names = trainloader.dataset.classes
print(class_names)
print("num_train = ", num_train)
print("num_val = ", num_val)

# def imshow(img):
#     img = img / 2 + 0.5     # unnormalize
#     npimg = img.numpy()
    
#     plt.imshow(np.transpose(npimg, (1, 2, 0)))
#     plt.show()# get some random training images
# #dataiter = iter(train_data_loader)
# batch_size=50
# images, labels = iter(trainloader).next()# show images
# imshow(torchvision.utils.make_grid(images))
# # print labels
# print(' '.join(f'{class_names[labels[j]]:5s}' for j in range(batch_size)))

print("Model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device",device)
# model = SimpleNet(num_classes=2).to(device)
model = BatchSimpleNet(num_classes=6).to(device)

#Loss and optimizer
loss_fn = nn.CrossEntropyLoss()  
learning_rate = 0.0001
optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate,weight_decay=1e-05)

#Define the lists to store the results of loss and accuracy
train_loss = []
val_loss = []
train_accuracy = []
val_accuracy = []
num_epochs = 50
#Training
for epoch in range(num_epochs): 
    start = time.time()
    correct = 0
    iterations = 0
    iter_train_loss = 0.0
    
    model.train()                   # Put the network into training mode
    
    for i, (inputs, labels) in enumerate(trainloader):
        inputs = Variable(inputs)
        labels = Variable(labels)
        
#         # If we have GPU, shift the data to GPU
# #        CUDA = torch.cuda.is_available()
#         if CUDA:
#             inputs = Variable(inputs.cuda())
#             labels = Variable(labels.cuda())
        
        optimizer.zero_grad()            # Clear off the gradient in (w = w - gradient)
        outputs = model(inputs)         
        loss = loss_fn(outputs, labels) 
#        print('loss=',loss.item())
        iter_train_loss += loss.item()        # Accumulate the loss
        loss.backward()                 # Backpropagation 
        optimizer.step()                # Update the weights
        
        # Record the correct predictions for training data 
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum()
        iterations += 1

    # Record the training loss
    train_loss.append(iter_train_loss/iterations)
    # Record the training accuracy
    train_accuracy.append((100 * correct / num_train))
    
    #Testing
    iter_val_loss = 0.0
    correct = 0
    iterations = 0

    model.eval()                    # Put the network into evaluation mode
    with torch.no_grad():
    
        for i, (inputs, labels) in enumerate(valloader):
            
            # Convert torch tensor to Variable
            inputs = Variable(inputs)
            labels = Variable(labels)
            
    # #        CUDA = torch.cuda.is_available()
    #         if CUDA:
    #             inputs = Variable(inputs.cuda())
    #             labels = Variable(labels.cuda())
            
            outputs = model(inputs)
            loss = loss_fn(outputs, labels) # Calculate the loss
            iter_val_loss += loss.item()

            # Record the correct predictions for training data
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum()
            
            iterations += 1

    # Record the Testing loss
    val_loss.append(iter_val_loss/iterations)
    # Record the Testing accuracy
    val_accuracy.append((100 * correct / num_val))
    stop = time.time()
    
    print ('Epoch {}/{}, Training Loss: {:.3f}, Training Accuracy: {:.3f}%, Validation Loss: {:.3f}, Validation Acc: {:.3f}%, Time: {}s'
            .format(epoch+1, num_epochs, train_loss[-1], train_accuracy[-1], val_loss[-1], val_accuracy[-1], stop-start))

#Run this if you want to save the model
# torch.save(model.state_dict(),'Simplenet_v1.pth')
torch.save(model.state_dict(),'BatchSimplenet_v1.pth')

# Loss
f = plt.figure(figsize=(10, 10))
plt.plot(train_loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.legend()
plt.show()

# Accuracy
f = plt.figure(figsize=(10, 10))
plt.plot(train_accuracy, label='Training Accuracy')
plt.plot(val_accuracy, label='Validation Accuracy')
plt.legend()
plt.show()