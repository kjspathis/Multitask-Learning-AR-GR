import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import math
from functools import partial
from collections import OrderedDict 
import sys

from models.baseline.basic_resnet400 import generate_resnets400
from models.baseline.pretrained_resnet400 import compare_model_keys
from dataloaders.multitask.task_routing import IgnoreTaskRouting, StaticTaskRouting, LearnedTaskRouting

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class LWSPretrainedResNet400(nn.Module):
    def __init__(
            self, 
            task_outputs, 
            model_depth,
            pretrained_model_path,
            num_freeze_layers=3,
            device='cpu'
        ):
        super(LWSPretrainedResNet400, self).__init__()
        
        self.task_outputs = task_outputs
        self.num_tasks = len(list(task_outputs.keys()))

        self.num_freeze_layers = num_freeze_layers
        self.device = device
        
        resnet_shortcut = 'A'
        if model_depth == 18 or model_depth == 34 :
            resnet_shortcut = 'A'
        else:
            resnet_shortcut = 'B'
   
        task_specific_models = []
        all_conv1, all_bn1, all_relu, all_maxpool = [], [], [], []
        all_layer1, all_layer2, all_layer3, all_layer4 = [], [], [], []
        all_avgpool, all_fc = [], []
        for _, task_classes in task_outputs.items():
            model_task = generate_resnets400(
                model_depth=model_depth,
                shortcut_type=resnet_shortcut,
                device=self.device
            )  

            checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            state_dict = checkpoint["state_dict"]
    
            new_state_dict = OrderedDict()
            for key, value in state_dict.items():
                new_key = key.replace("module.", "")  
                new_state_dict[new_key] = value

            model_task.load_state_dict(new_state_dict)
            num_features = model_task.fc.in_features
            model_task.fc = nn.Linear(num_features, task_classes)

            if self.num_freeze_layers > 0:
                self.freeze_layers(model=model_task)

            task_specific_models.append(model_task) 

            all_conv1.append(model_task.conv1)
            all_bn1.append(model_task.bn1)
            all_relu.append(model_task.relu)
            all_maxpool.append(model_task.maxpool)

            all_layer1.append(model_task.layer1)
            all_layer2.append(model_task.layer2)
            all_layer3.append(model_task.layer3)
            all_layer4.append(model_task.layer4)

            all_avgpool.append(model_task.avgpool)
            all_fc.append(model_task.fc)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        
        self.conv1 = IgnoreTaskRouting(wrapped=all_conv1[0])
        self.bn1 = IgnoreTaskRouting(wrapped=all_bn1[0])
        self.relu = IgnoreTaskRouting(wrapped=all_relu[0])
        self.maxpool = IgnoreTaskRouting(wrapped=all_maxpool[0])
        self.layer1 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=all_layer1)
        self.layer2 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=all_layer2)
        self.layer3 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=all_layer3)
        self.layer4 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=all_layer4)
        self.avgpool = IgnoreTaskRouting(wrapped=all_avgpool[0])
        self.flatten = IgnoreTaskRouting(wrapped=Flatten())
        self.fc = StaticTaskRouting(self.num_tasks, all_fc)

        #self.print_grad_status() 

    def freeze_layers(self, model):
        # Freeze all layers before the ft_begin_index
        for name, param in model.named_parameters():
            # Freeze 'conv1' and 'bn1' layers explicitly
            if 'conv1' in name and 'layer' not in name:
                param.requires_grad = False
            if 'bn1' in name and 'layer' not in name:
                param.requires_grad = False
            # Freeze layers based on the num_freeze_layers value
            elif any(f'layer{i}' in name for i in range(1, self.num_freeze_layers)):
                param.requires_grad = False

    def print_grad_status(self):
        print("\nLayer-wise grad status:")
        for name, param in self.model.named_parameters():
            print(f"{name}: requires_grad={param.requires_grad}")

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)

        x = (x[0].view(x[0].size(0), -1), x[1])
        x = self.fc(x)
        return x