#######################################################################################################################################################
###                       Many Task Learning with Task Routing Custom Implementation by Konstantinos Spathis                              ### start ### 
#######################################################################################################################################################

import torch.nn as nn
import numpy as np
import torch
from typing import Callable, Optional, Tuple, Union, List, Sequence


class TaskRouter(nn.Module):
    def __init__(
            self,
            num_tasks,
            num_channels,
            sigma, 
            frames_per_clip,
            device
        ):
        super(TaskRouter, self).__init__()

        self.num_tasks = num_tasks
        self.num_channels = num_channels
        self.sigma = sigma
        #self.sigma = nn.Parameter(torch.tensor([sigma], dtype=torch.float32))
        self.frames_per_clip = frames_per_clip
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
        mask = mask.unsqueeze(2).unsqueeze(3).unsqueeze(4)
        x = torch.mul(input=x.data, other=mask)
        #x = (x, task)
        return x

class Convolution3D(nn.Conv3d):
    def __init__(
            self, 
            in_planes: int, 
            mid_planes: int, 
            out_planes: int, 
            kernel_size : Union[int,Tuple] = (3, 3, 3), 
            stride: Union[int,Tuple] = 1,
            padding: Union[int,Tuple] = 1, 
            bias: bool = False
        ):
        super(Convolution3D, self).__init__(
            in_channels=in_planes, 
            out_channels=out_planes,
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            bias=bias    
        )
    
    @staticmethod
    def get_downsample_stride(stride: int) -> Tuple[int, int, int]:
        downsample_stride = (stride, stride, stride)
        return downsample_stride

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(
            self, 
            in_planes: int, 
            out_planes: int, 
            conv_builder: Callable[..., nn.Module], 
            stride: Union[int,Tuple] = 1, 
            downsample: Optional[nn.Module] = None
        ):
        mid_planes = (in_planes * out_planes * 3 * 3 * 3) // (in_planes * 3 * 3 + 3 * out_planes)
        super(BasicBlock, self).__init__()
        
        self.conv1 = conv_builder(in_planes=in_planes, mid_planes=mid_planes, out_planes=out_planes, stride=stride)
        self.bn1 = nn.BatchNorm3d(out_planes)
        
        self.conv2 = conv_builder(in_planes=out_planes, mid_planes=mid_planes, out_planes=out_planes, stride=stride)
        self.bn2 = nn.BatchNorm3d(out_planes)
        
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class MaTLResnet(nn.Module):
    def __init__(
            self,
            task_outputs,
            block: BasicBlock, 
            conv_makers: Sequence[Convolution3D], 
            layers: List[int], 
            sigma: float,
            frames_per_clip : int,
            device: torch.device
        ) -> None:
        super().__init__()
        
        self.task_outputs = task_outputs
        self.num_tasks = len(list(task_outputs.keys()))
        self.sigma = sigma
        self.frames_per_clip = frames_per_clip
        self.device = device
        self.in_planes = 64
         
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels=3, out_channels=64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True)
        )       
        self.layer1 = self.make_layer(block, conv_makers[0], 64, layers[0], stride=1)
         
        self.task_router1 = TaskRouter(num_tasks=self.num_tasks, num_channels=64, sigma=self.sigma, frames_per_clip=self.frames_per_clip, device=self.device)
         
        self.layer2 = self.make_layer(block, conv_makers[1], 128, layers[1], stride=2)
         
        self.task_router2 = TaskRouter(num_tasks=self.num_tasks, num_channels=128, sigma=self.sigma, frames_per_clip=self.frames_per_clip, device=self.device)
         
        self.layer3 = self.make_layer(block, conv_makers[2], 256, layers[2], stride=2)
         
        self.task_router3 = TaskRouter(num_tasks=self.num_tasks, num_channels=256, sigma=self.sigma, frames_per_clip=self.frames_per_clip, device=self.device)
         
        self.layer4 = self.make_layer(block, conv_makers[3], 512, layers[3], stride=2)
         
        self.task_router4 = TaskRouter(num_tasks=self.num_tasks, num_channels=512, sigma=self.sigma, frames_per_clip=self.frames_per_clip, device=self.device)
         
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))

        fc_layers_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_task_i = nn.Linear(512 * block.expansion, task_classes)
            fc_layers_per_tasks.append([str(task_id), fc_task_i])        
        self.fc = nn.ModuleDict(fc_layers_per_tasks)
        
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, block: BasicBlock, conv_builder: Convolution3D, out_planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None

        if stride != 1 or self.in_planes != out_planes * block.expansion:
            ds_stride = conv_builder.get_downsample_stride(stride)
            downsample = nn.Sequential(
                nn.Conv3d(self.in_planes, out_planes * block.expansion, kernel_size=1, stride=ds_stride, bias=False),
                nn.BatchNorm3d(out_planes * block.expansion),
                nn.MaxPool3d(kernel_size=1, stride=ds_stride, padding=0)
            )
        layers = []
        block_1 = block(in_planes=self.in_planes, out_planes=out_planes, conv_builder=conv_builder, stride=stride, downsample=downsample)
        layers.append(block_1)

        self.in_planes = out_planes * block.expansion
        for i in range(1, blocks):
            block_i = block(in_planes=self.in_planes, out_planes=out_planes, conv_builder=conv_builder)
            layers.append(block_i)

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, task = x
        x = self.stem(x)
        x = self.layer1(x)
        x = self.task_router1((x, task))
        x = self.layer2(x)
        x = self.task_router2((x, task))
        x = self.layer3(x)
        x = self.task_router3((x, task))
        x = self.layer4(x)
        x = self.task_router4((x, task))
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc[str(task)](x)
        x = (x, task)
        return x

#######################################################################################################################################################
###                       Many Task Learning with Task Routing Custom Implementation by Konstantinos Spathis                                ### end ### 
#######################################################################################################################################################

#######################################################################################################################################################
###                                              Many Task Learning with Task Routing                                                               ### 
### implementation of the paper: https://arxiv.org/pdf/1903.12117v1.pdf according to the github https://github.com/gstrezoski/TaskRouting ### start ###
#######################################################################################################################################################

# import torch.nn as nn
# import numpy as np
# import torch

# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# class TaskRouter(nn.Module):

#     r""" Applies task specific masking out individual units in a layer.

#         Args:
#         unit_count  (int): Number of input channels going into the Task Routing layer.
#         task_count  (int): Number of tasks. (IN STL it applies to number of output classes)
#         sigma (int): Ratio for routed units per task.
#     """

#     def __init__(self, unit_count, task_count, sigma, name="TaskRouter"):

#         super(TaskRouter, self).__init__()

#         self.use_routing = True
#         self.name = name
#         self.unit_count = unit_count
#         # Just initilize it with 0. This gets changed right after the model is loaded so the value is never used.
#         # We store the active mask for the Task Routing Layer here.
#         self.active_task = 0

#         if sigma!=0:
#             self._unit_mapping = torch.ones((task_count, unit_count))
#             self._unit_mapping[np.arange(task_count)[:, None], np.random.rand(task_count, unit_count).argsort(1)[:, :sigma]] = 0
#             self._unit_mapping = torch.nn.Parameter(self._unit_mapping)
#             # # torch.Size([num_tasks, num_channels]) of ones
#             # self._unit_mapping = torch.ones((num_tasks, num_channels))  
#             # # a = np.arange(num_tasks)[:, None] # shape : (num_tasks, 1)
#             # # b = np.random.rand(num_tasks, num_channels) : shape (num_tasks, num_channels) of random numbers
#             # # c = np.random.rand(num_tasks, num_channels).argsort(1) : shape (num_tasks, num_channels) of random numbers sorted in axis 1 ascending order
#             # # d = np.random.rand(num_tasks, num_channels).argsort(1)[:, :sigma] : shape (num_tasks, sigma)
#             # self._unit_mapping[np.arange(num_tasks)[:, None], np.random.rand(num_tasks, num_channels).argsort(1)[:, :sigma]] = 0
#             # self._unit_mapping = torch.nn.Parameter(self._unit_mapping)
#         else:
#             self._unit_mapping = torch.ones((task_count, unit_count))
#             self.use_knockout = False
#             print("Not using Routing! Sigma is 0")

#     def get_unit_mapping(self):

#         return self._unit_mapping

#     def set_active_task(self, active_task):

#         self.active_task = active_task
#         return active_task

#     def forward(self, input):

#         if not self.use_routing:
#             return input

#         # torch.Size([x_channels, num_channels, 1, 1]) active task in each element
#         mask = torch.index_select(self._unit_mapping, 0, (torch.ones(input.shape[0])*self.active_task).long().to(device))\
#             .unsqueeze(2).unsqueeze(3)
#         input.data.mul_(mask)

#         return input

# import torch, pdb
# import torch.nn as nn
# import torch.utils.model_zoo as model_zoo
# import torch.nn.functional as F

# __all__ = [
#     'VGG', 'vgg11', 'vgg11_bn',
# ]


# model_urls = {
#     'vgg11': 'https://download.pytorch.org/models/vgg11-bbd30ac9.pth',
#     'vgg11_bn': 'https://download.pytorch.org/models/vgg11_bn-6002323d.pth',
# }


# class VGG(nn.Module):

#     def __init__(self, features, task_count=10, init_weights=True, active_task=0, bottleneck_spatial=[7,7]):
#         super(VGG, self).__init__()
#         self.features = features
#         self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
#         self.task_count = task_count
        
#         self.active_task = active_task
#         for ix in range(self.task_count):
#             self.add_module("classifier_" + str(ix), nn.Sequential(
#                 nn.Linear(1024 * bottleneck_spatial[0] * bottleneck_spatial[1], 2)
#             ))

#         if init_weights:
#             self._initialize_weights()

#     def forward(self, x):
#         x = self.features(x)
#         x = self.avgpool(x)
#         x = x.view(x.size(0), -1)

#         output = self.get_layer("classifier_" + str(self.active_task)).forward(x)

#         return output

#     def set_active_task(self, active_task):
#         self.active_task = active_task
#         return active_task

#     def get_layer(self, name):
#         return getattr(self, name)

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.constant_(m.bias, 0)
#             elif isinstance(m, nn.BatchNorm2d):
#                 nn.init.constant_(m.weight, 1)
#                 nn.init.constant_(m.bias, 0)
#             elif isinstance(m, nn.Linear):
#                 nn.init.normal_(m.weight, 0, 0.01)
#                 nn.init.constant_(m.bias, 0)


# def make_layers(cfg, task_count, sigma, batch_norm=False):
#     layers = []
#     in_channels = 3
#     for ix, v in enumerate(cfg):
#         if v == 'M':
#             layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
#         else:
#             conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
#             router = TaskRouter(v, task_count, int(v * sigma), "taskrouter_"+str(ix))
#             if batch_norm:
#                 layers += [conv2d, nn.BatchNorm2d(v), router, nn.ReLU(inplace=True)]
#             else:
#                 layers += [conv2d, router, nn.ReLU(inplace=True)]
#             in_channels = v
#     return nn.Sequential(*layers)


# cfg = {
#     'A': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
# }


# def vgg11(pretrained=False, task_count=10, sigma=0.5, **kwargs):
#     """VGG 11-layer model (configuration "A")
#     Args:
#         pretrained (bool): If True, returns a model pre-trained on ImageNet
#     """
#     if pretrained:
#         kwargs['init_weights'] = False
#     model = VGG(make_layers(cfg['A'], task_count, sigma), task_count, **kwargs)
#     if pretrained:
#         model.load_state_dict(model_zoo.load_url(model_urls['vgg11']))
#     return model


# def vgg11_bn(pretrained=False, task_count=10, sigma=0.5, **kwargs):
#     """VGG 11-layer model (configuration "A") with batch normalization
#     Args:
#         pretrained (bool): If True, returns a model pre-trained on ImageNet
#     """
#     if pretrained:
#         kwargs['init_weights'] = False
#     model = VGG(make_layers(cfg['A'], task_count, sigma), task_count, **kwargs)
#     if pretrained:
#         model.load_state_dict(model_zoo.load_url(model_urls['vgg11_bn']))
#     return model

#######################################################################################################################################################
###                                              Many Task Learning with Task Routing                                                               ### 
###  implementation of the paper: https://arxiv.org/pdf/1903.12117v1.pdf according to the github https://github.com/gstrezoski/TaskRouting  ### end ###
#######################################################################################################################################################

