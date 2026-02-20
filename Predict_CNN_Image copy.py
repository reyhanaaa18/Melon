# -*- coding: utf-8 -*-
"""
Created on Tue Aug 20 11:53:34 2019

@author: Admin
"""
import os
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets 
from torch.autograd import Variable
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
# from NetModel import *
from BatchNetModel import *
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import roc_auc_score
import pandas as pd 
import seaborn as sns
# from BatchNetModel import SimpleNet 

data_dir = 'test'

transform_ori_predict = transforms.Compose([#transforms.Grayscale(),  #convert to 1 channel
                                    transforms.Resize(100),
                                    transforms.ToTensor(),                  #convert the image to a Tensor
                                    # transforms.Normalize([0.4720], [0.1618])])  #normalize the image
                                    transforms.Normalize([0.5], [0.5])])  #normalize the image
#Load our dataset
predict_dataset = datasets.ImageFolder(os.path.join(data_dir, ''),
                                     transform = transform_ori_predict)

print(predict_dataset)

predict_load = torch.utils.data.DataLoader(dataset = predict_dataset, batch_size = 82, shuffle = False, num_workers=0)      #Shuffle to create a mixed batches of 100 of cat & dog images
                        
print("Classes: ")
label_names = predict_dataset.classes
print(predict_dataset.classes)
print("Test Data = ", len(predict_dataset))       

print("Model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device",device)
#model = SimpleNet(num_classes=6).to(device)
model = BatchSimpleNet(num_classes=6).to(device)  
    
#Run this if you want to load the model
#model.load_state_dict(torch.load('Simplenet_v1.pth'))
model.load_state_dict(torch.load('BatchSimplenet_v1.pth'))

model.eval()

def predict_image():
    correct=0
    total=0
    # MSE=0.0
    # MAE=0.0
  
    for i, (inputs, labels) in enumerate(predict_load):
        # Convert torch tensor to Variable
        inputs = Variable(inputs)
        labels = Variable(labels)
        
        # if CUDA:
        #     inputs = Variable(inputs.cuda())
        #     labels = Variable(labels.cuda())
            
        #Predict classes using images from the test set
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        
        predicted = predicted.cpu().numpy()
        total += labels.size(0)
        labels = labels.cpu().numpy()
        correct += (predicted == labels).sum().item()
        print('labels=', labels, 'prediction=', predicted)
        # blue_dot, = plt.plot(labels, labels, 'bo')
        # red_dot, = plt.plot(labels, predicted, 'ro')
        # MSE += np.square(labels - predicted).sum()
        # MAE += np.abs(labels - predicted).sum()
    accuracy = 100 * correct / total
    # MSE = MSE / total
    # MAE = MAE / total
    # plt.title("Prediction Result")
    # plt.legend(loc='upper center')
    # plt.legend([blue_dot,red_dot], ["Actual", "Prediction"])
    # arr = confusion_matrix(y_test.view(-1).detach().cpu().numpy(), predicted.view(-1).detach().cpu().numpy())
    arr = confusion_matrix(labels, predicted)
    class_names = predict_dataset.classes
    print(class_names)
    df_cm = pd.DataFrame(arr, class_names, class_names)
    plt.figure(figsize = (9,6))
    sns.heatmap(df_cm, annot=True, fmt="d", cmap='BuGn')
    plt.xlabel("Prediction")
    plt.ylabel("label")
    plt.show()
    # accuracy: (tp + tn) / (p + n)
    accuracy1 = accuracy_score(labels, predicted)
    print('Accuracy: %f' % accuracy1)
    # precision tp / (tp + fp)
    precision = precision_score(labels, predicted)
    print('Precision: %f' % precision)
    # recall: tp / (tp + fn)]e
    recall = recall_score(labels, predicted)
    print('Recall: %f' % recall)
    # f1: 2 tp / (2 tp + fp + fn)
    f1 = f1_score(labels, predicted)
    print('F1 score: %f' % f1)

    # # kappa
    # kappa = cohen_kappa_score(testy, yhat_classes)
    # print('Cohens kappa: %f' % kappa)
    # # ROC AUC
    # auc = roc_auc_score(testy, yhat_probs)
    # print('ROC AUC: %f' % auc)
    return accuracy

if __name__ == "__main__":
    cuda_avail = torch.cuda.is_available()
    accuracy = predict_image()
    # print('MSE =', MSE)
    # print('MAE =', MAE)
    print('Accuracy =', accuracy)