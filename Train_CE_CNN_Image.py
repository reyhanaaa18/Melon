# Import necessary libraries
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torchvision
from torchvision import datasets, transforms
from BatchNetModel import BatchSimpleNet  # Ensure this is your custom model class
import time
import pandas as pd  # Import pandas for creating summary tables

data_dir = 'train'  # Ensure this directory exists and contains correctly structured image folders

def load_split_train_test(datadir, valid_size=0.2):
    # Define data transforms
    train_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomAffine((-90, 90)), 
        transforms.Resize((100, 100)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  
    ])
    
    # Load dataset and create train/validation split
    train_data = datasets.ImageFolder(datadir, transform=train_transforms)   
    num_train = len(train_data)
    indices = list(range(num_train))
    split = int(np.floor(valid_size * num_train))
    np.random.shuffle(indices)
    train_idx, val_idx = indices[split:], indices[:split]
    
    from torch.utils.data.sampler import SubsetRandomSampler
    train_sampler = SubsetRandomSampler(train_idx)
    val_sampler = SubsetRandomSampler(val_idx)
    
    trainloader = torch.utils.data.DataLoader(train_data, sampler=train_sampler, batch_size=50)
    valloader = torch.utils.data.DataLoader(train_data, sampler=val_sampler, batch_size=50)
    
    return trainloader, valloader, len(train_sampler), len(val_sampler)

# Load data and print class names
trainloader, valloader, num_train, num_val = load_split_train_test(data_dir, 0.1)
class_names = trainloader.dataset.classes
print("Class names:", class_names)
print("num_train =", num_train)
print("num_val =", num_val)

# Function to display images
def imshow(img):
    img = img / 2 + 0.5     # unnormalize
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis('off')  # Hide axes
    plt.show()

# Display some training images
batch_size = 50
images, labels = next(iter(trainloader))
imshow(torchvision.utils.make_grid(images))
print(' '.join(f'{class_names[labels[j]]:5s}' for j in range(batch_size)))

# Model setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Ensure BatchSimpleNet is properly defined in BatchNetModel
model = BatchSimpleNet(num_classes=len(class_names)).to(device)

# Loss and optimizer
loss_fn = nn.CrossEntropyLoss()  
learning_rate = 0.0001
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-05)

# Define lists to store the results of loss and accuracy
train_loss = []
val_loss = []
train_accuracy = []
val_accuracy = []
num_epochs = 50  # Ensure num_epochs is defined

# Training
for epoch in range(num_epochs): 
    start = time.time()
    correct = 0
    total_train_samples = 0  # Track total training samples
    iter_train_loss = 0.0
    
    model.train()  # Put the network into training mode
    
    for inputs, labels in trainloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()  # Clear the gradients
        outputs = model(inputs)
        loss = loss_fn(outputs, labels)
        iter_train_loss += loss.item()
        loss.backward()  # Backpropagation 
        optimizer.step()  # Update the weights
        
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total_train_samples += labels.size(0)  # Add the number of samples in this batch

    train_loss.append(iter_train_loss / len(trainloader))  # average loss over batches
    train_accuracy.append(100 * correct / total_train_samples)  # Calculate training accuracy
    
    # Validation
    iter_val_loss = 0.0
    correct = 0
    total_val_samples = 0  # Track total validation samples

    model.eval()  # Put the network into evaluation mode
    with torch.no_grad():
        for inputs, labels in valloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)
            iter_val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total_val_samples += labels.size(0)  # Add the number of samples in this batch

    val_loss.append(iter_val_loss / len(valloader))  # average loss over batches
    val_accuracy.append(100 * correct / total_val_samples)  # Calculate validation accuracy
    stop = time.time()
    
    print('Epoch {}/{}, Training Loss: {:.3f}, Training Accuracy: {:.3f}%, Validation Loss: {:.3f}, Validation Acc: {:.3f}%, Time: {:.2f}s'
          .format(epoch + 1, num_epochs, train_loss[-1], train_accuracy[-1], val_loss[-1], val_accuracy[-1], stop - start))

# After the training loop, create a DataFrame to display the results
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

# Save the summary to a CSV file if needed
results.to_csv('training_summary_CNN.csv', index=False)

# Save the model
torch.save(model.state_dict(), 'BatchSimplenet0.1(0.2)_v1.pth')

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
