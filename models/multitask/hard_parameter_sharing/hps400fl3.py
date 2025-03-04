import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import math
from functools import partial
from collections import OrderedDict 
import sys

from models.baseline.basic_resnet400 import generate_resnets400, downsample_basic_block, BasicBlock
from models.baseline.pretrained_resnet400 import compare_model_keys


class HPSPretrainedResNet400FL3(nn.Module):
    def __init__(
            self, 
            task_outputs, 
            model_depth,
            pretrained_model_path,
            num_freeze_layers=3,
            device='cpu',
            sample_size=112, 
            sample_duration=32
        ):
        super(HPSPretrainedResNet400FL3, self).__init__()
        
        self.task_outputs = task_outputs
        self.num_freeze_layers = num_freeze_layers
        self.device = device
        self.inplanes = 128
        
        resnet_shortcut = 'A'
        if model_depth == 18:
            resnet_shortcut = 'A'
            layer_3 = 2
            layer_4 = 2
        elif model_depth == 34:
            resnet_shortcut = 'A'
            layer_3 = 6
            layer_4 = 3
        elif model_depth == 50:
            resnet_shortcut = 'B'
            layer_3 = 6
            layer_4 = 3
        elif model_depth == 101:
            resnet_shortcut = 'B'
            layer_3 = 23
            layer_4 = 3
        elif model_depth == 152:
            resnet_shortcut = 'B'
            layer_3 = 36
            layer_4 = 3
        elif model_depth == 200:
            resnet_shortcut = 'B'
            layer_3 = 36
            layer_4 = 3
        else:
            print("Wrong input for the layers of the ResNet!")

        self.model = generate_resnets400(
            model_depth=model_depth,
            shortcut_type=resnet_shortcut,
            device=self.device
        )   

        checkpoint = torch.load(pretrained_model_path, map_location=self.device)
        state_dict = checkpoint["state_dict"]

        # Remove 'module.' prefix if it exists
        new_state_dict = OrderedDict()
        for key, value in state_dict.items():
            new_key = key.replace("module.", "")  # Remove the 'module.' prefix
            # new_key = '.'.join(key.split('.')[1:])
            new_state_dict[new_key] = value
        
        #compare_model_keys(model=self.model, state_dict=new_state_dict)

        self.model.load_state_dict(new_state_dict)
        
        num_features = self.model.fc.in_features
        fc_layers_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_task_i = nn.Linear(num_features, task_classes)
            fc_layers_per_tasks.append([str(task_id), fc_task_i])        
        self.fc = nn.ModuleDict(fc_layers_per_tasks)

        if self.num_freeze_layers > 0:
            self.freeze_layers()

        self.model.layer3 = self._make_layer(BasicBlock, 256, layer_3, resnet_shortcut, stride=2)
        self.model.layer4 = self._make_layer(BasicBlock, 512, layer_4, resnet_shortcut, stride=2)
        
        last_duration = int(math.ceil(sample_duration / 16))
        last_size = int(math.ceil(sample_size / 32))
        
        self.model.avgpool = nn.AvgPool3d((last_duration, last_size, last_size), stride=1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        
        for layer in [self.model.layer3, self.model.layer4]:
            for m in layer.modules():
                if isinstance(m, nn.Conv3d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm3d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

        self.print_grad_status() 

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            if shortcut_type == 'A':
                downsample = partial(
                    downsample_basic_block,
                    planes=planes * block.expansion,
                    stride=stride,
                    device=self.device)
            else:
                downsample = nn.Sequential(
                    nn.Conv3d(
                        self.inplanes,
                        planes * block.expansion,
                        kernel_size=1,
                        stride=stride,
                        bias=False), nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)
    
    def freeze_layers(self):
        # Freeze all layers before the ft_begin_index
        for name, param in self.model.named_parameters():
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
        x, task = x
        
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)

        x = self.model.avgpool(x)

        x = x.view(x.size(0), -1)
        
        x = self.fc[str(task)](x)
        x = (x, task)
        
        return x