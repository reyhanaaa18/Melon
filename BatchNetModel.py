# -*- coding: utf-8 -*-
"""
Created on Fri Sep  9 22:58:20 2022

@author: Arna
"""
import torch
import torch.nn as nn
from torchsummary import summary

class BatchSimpleNet(nn.Module):
    def __init__(self, num_classes):
        super(BatchSimpleNet, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=4, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.batchnorm = nn.BatchNorm2d(4)

        self.conv2 = nn.Conv2d(in_channels=4, out_channels=8, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()

        self.conv3 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.relu3 = nn.ReLU()
        
        self.relu = nn.ReLU()
        
        # self.pool = nn.MaxPool2d(kernel_size=2)
        self.pool = nn.AvgPool2d(kernel_size=2)
        
        self.fc1 = nn.Linear(in_features= 10000, out_features=512)
        self.batchnorm1d = nn.BatchNorm1d(512)

        self.fc2 = nn.Linear(in_features=512, out_features=num_classes)
        
        self.dropout = nn.Dropout(0.25)

    def forward(self, input):
#        print("output before flat",input.shape)
        output = self.conv1(input)
        output = self.relu1(output)
        output = self.pool1(output)
        output = self.batchnorm(output)
#        print("output before flat",output.shape)  
        output = self.conv2(output)
        output = self.relu2(output)
#        print("output before flat",output.shape) 
        output = self.conv3(output)
        output = self.relu3(output)

        output = self.pool(output)
        # print("output before flat",output.shape)
        output = torch.flatten(output, 1)
    
        output = self.dropout(output)
        # print("output before flat",output.shape)
        output = self.relu(self.fc1(output))
        output = self.batchnorm1d(output)
        
        # print("output before flat",output.shape)
        output = self.fc2(output)
        # print("output before flat",output.shape)
        return output

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(device)

# model = BatchSimpleNet(num_classes=2).to(device)
# summary(model, input_size=(1, 100, 100))
