import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import math
from functools import partial
from collections import OrderedDict 
import sys

from models.baseline.basic_resnet400 import generate_resnets400


class TaskRouter(nn.Module):
    def __init__(
            self,
            num_tasks,
            num_channels,
            sigma, 
            device
        ):
        super(TaskRouter, self).__init__()

        self.num_tasks = num_tasks
        self.num_channels = num_channels
        self.sigma = sigma
        #self.sigma = nn.Parameter(torch.tensor([sigma], dtype=torch.float32))
        self.device = device
        self.convs_to_keep = int(self.sigma*self.num_channels)
    
        if sigma!=0:
            self._unit_mapping = torch.ones((self.num_tasks, self.num_channels))                # torch.Size([num_tasks, num_channels]) of ones
            tasks_list = np.arange(self.num_tasks)[:, None]                                     # shape : (num_tasks, 1)
            random_convs = np.random.rand(self.num_tasks, self.num_channels).argsort(1)         # shape (num_tasks, num_channels) of random numbers sorted in axis 1 ascending order
            random_convs_choice = random_convs[:, :self.convs_to_keep]                          # shape (num_tasks, int(sigma*num_channels)
            self._unit_mapping[tasks_list, random_convs_choice] = 0                             # torch.Size([num_tasks, num_channels]) of ones with sigma*num_channels random elements set to 0
            self._unit_mapping = torch.nn.Parameter(self._unit_mapping)
        else:
            self._unit_mapping = torch.ones((self.num_tasks, self.num_channels))
            print("Not using Routing! Sigma is 0")
    
    def forward(self, x):
        x, task = x
        batch_size, x_channels, x_frames, height, width = x.size()
        # torch.Size([x_channels, num_channels, 1, 1]) active task in each element
        # chooses the indices specified by the (torch.ones(x_channels)*task).long() according to dim 0 of the _unit_mapping
        
        mask = torch.index_select(input=self._unit_mapping, dim=0, index=(torch.ones(batch_size)*task).long().to(self.device))
        #mask = torch.index_select(input=self._unit_mapping, dim=0, index=(torch.ones(batch_size)*task).long())
        
        mask = mask.unsqueeze(2).unsqueeze(3).unsqueeze(4)
        #x = torch.mul(input=x.data, other=mask)
        x.data.mul_(mask)

        #x = (x, task)
        return x

def conv3x3x3(in_planes, out_planes, stride=1):
    # 3x3x3 convolution with padding
    return nn.Conv3d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False)

def downsample_basic_block(x, planes, stride, device):
    out = F.avg_pool3d(x, kernel_size=1, stride=stride)
    zero_pads = torch.Tensor(
        out.size(0), planes - out.size(1), out.size(2), out.size(3),
        out.size(4)).zero_()
    if isinstance(out.data, torch.cuda.FloatTensor):
        # zero_pads = zero_pads.cuda()
        zero_pads = zero_pads.to(device)
    out = Variable(torch.cat([out.data, zero_pads], dim=1))
    return out

class TaskRoutingBlock(nn.Module):
    expansion = 1

    def __init__(
            self,
            num_tasks,
            sigma,
            device, 
            inplanes, 
            planes, 
            stride=1, 
            downsample=None
        ):
        super(TaskRoutingBlock, self).__init__()
        
        self.conv1 = conv3x3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.trl1 = TaskRouter(num_tasks=num_tasks, num_channels=planes, sigma=sigma, device=device)
        
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.trl2 = TaskRouter(num_tasks=num_tasks, num_channels=planes, sigma=sigma, device=device)
        
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        x, task = x
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.trl1((out, task))
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.trl2((out, task))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        out = (out, task)
        return out


class MaTLPretrainedResNet400FL3(nn.Module):
    def __init__(
            self, 
            task_outputs,
            sigma,
            model_depth,
            pretrained_model_path,
            num_freeze_layers=3,
            device='cpu'
        ):
        super(MaTLPretrainedResNet400FL3, self).__init__()
        
        self.task_outputs = task_outputs
        self.num_tasks = len(list(task_outputs.keys()))
        self.num_freeze_layers = num_freeze_layers
        self.sigma = sigma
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
        
        if self.num_freeze_layers > 0:
            self.freeze_layers()

        self.model.layer3 = self._make_layer(TaskRoutingBlock, 256, layer_3, resnet_shortcut, stride=2)
        self.model.layer4 = self._make_layer(TaskRoutingBlock, 512, layer_4, resnet_shortcut, stride=2)
        
        num_features = self.model.fc.in_features
        fc_layers_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_task_i = nn.Linear(num_features, task_classes)
            fc_layers_per_tasks.append([str(task_id), fc_task_i])        
        self.model.fc = nn.ModuleDict(fc_layers_per_tasks)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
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
        block_0 = block(
            num_tasks=self.num_tasks,
            sigma=self.sigma,
            device=self.device,
            inplanes=self.inplanes, 
            planes=planes,
            stride=stride, 
            downsample=downsample
        )
        layers.append(block_0)
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            block_i = block(
                num_tasks=self.num_tasks,
                sigma=self.sigma,
                device=self.device,
                inplanes=self.inplanes, 
                planes=planes
            )
            layers.append(block_i)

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

        x = self.model.layer3((x, task))
        x = self.model.layer4((x, task))

        x = self.model.avgpool(x)
        x = x.view(x.size(0), -1)

        x = self.model.fc[str(task)](x)

        x = (x, task)
        return x