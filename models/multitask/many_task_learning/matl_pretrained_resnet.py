#######################################################################################################################################################
###                       Many Task Learning with Task Routing Custom Implementation by Konstantinos Spathis                              ### start ### 
#######################################################################################################################################################

import numpy as np
import sys
import torch
import torch.nn as nn
from torchvision.models.video import r3d_18, R3D_18_Weights, r2plus1d_18, R2Plus1D_18_Weights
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
        #mask = torch.index_select(input=self._unit_mapping, dim=0, index=(torch.ones(batch_size)*task).long())
        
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

class BasicStem(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv3d(in_channels=3, out_channels=64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
            nn.BatchNorm3d(num_features=64),
            nn.ReLU(inplace=True),
        )

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class ResNet(nn.Module):
    def __init__(
            self, 
            block: BasicBlock, 
            conv_makers: Sequence[Convolution3D], 
            layers: List[int], 
            stem: Callable[..., nn.Module], 
            num_classes: int
        ):
        super(ResNet, self).__init__()
        self.num_classes = num_classes
        self.in_planes = 64
        self.stem = stem()        
        self.layer1 = self.make_layer(block, conv_makers[0], 64, layers[0], stride=1)
        self.layer2 = self.make_layer(block, conv_makers[1], 128, layers[1], stride=2)
        self.layer3 = self.make_layer(block, conv_makers[2], 256, layers[2], stride=2)
        self.layer4 = self.make_layer(block, conv_makers[3], 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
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
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x

#######################################################################################################################################################
#######################################################################################################################################################
class TaskSequential(nn.Module):
    def __init__(self, *args):
        super(TaskSequential, self).__init__()
        self.module_list = nn.ModuleList(args)

    def forward(self, x, task):
        for module in self.module_list:
            x = module(x, task)
        return x
    
class TaskRoutingBlock(nn.Module):
    expansion = 1
    def __init__(
            self, 
            num_tasks: int,
            sigma: float,
            device: torch.device,
            in_planes: int, 
            out_planes: int, 
            conv_builder: Callable[..., nn.Module], 
            stride: Union[int,Tuple] = 1, 
            downsample: Optional[nn.Module] = None
        ):
        mid_planes = (in_planes * out_planes * 3 * 3 * 3) // (in_planes * 3 * 3 + 3 * out_planes)
        super(TaskRoutingBlock, self).__init__()
        
        self.conv1 = conv_builder(in_planes=in_planes, mid_planes=mid_planes, out_planes=out_planes, stride=stride)
        self.bn1 = nn.BatchNorm3d(out_planes)
        self.task_router1 = TaskRouter(num_tasks=num_tasks, num_channels=out_planes, sigma=sigma, frames_per_clip=32, device=device)
         
        self.conv2 = conv_builder(in_planes=out_planes, mid_planes=mid_planes, out_planes=out_planes, stride=stride)
        self.bn2 = nn.BatchNorm3d(out_planes)
        self.task_router2 = TaskRouter(num_tasks=num_tasks, num_channels=out_planes, sigma=sigma, frames_per_clip=32, device=device)
        
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor, task: int) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.task_router1((out, task))
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.task_router2((out, task))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out
    
class MaTLPretrainedResnetVideo(nn.Module):
    def __init__(
            self,
            task_outputs: dict,
            sigma: float,
            device: torch.device,
            dataset_pretrained_model_chooser: str,
            pretrained_model_path: str,
            frames_per_clip: int=32,
            num_freeze_layers: int=3
        ) -> None:
        super().__init__()
        
        self.task_outputs = task_outputs
        self.num_tasks = len(list(task_outputs.keys()))
        self.sigma = sigma
        self.frames_per_clip = frames_per_clip
        self.device = device
        self.in_planes = 128
        
        ########## Task Routing Layers ##########
        self.layer3 = self.make_layer(block=TaskRoutingBlock, conv_builder=Convolution3D, out_planes=256, blocks=2, stride=2)
        self.layer4 = self.make_layer(block=TaskRoutingBlock, conv_builder=Convolution3D, out_planes=512, blocks=2, stride=2)

        # for m in self.modules():
        #     if isinstance(m, nn.Conv3d):
        #         nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        #         if m.bias is not None:
        #             nn.init.constant_(m.bias, 0)
        #     elif isinstance(m, nn.BatchNorm3d):
        #         nn.init.constant_(m.weight, 1)
        #         nn.init.constant_(m.bias, 0)
        #     elif isinstance(m, nn.Linear):
        #         nn.init.normal_(m.weight, 0, 0.01)
        #         nn.init.constant_(m.bias, 0)

        ############### Pretrained Resnet ###############
        self.num_freeze_layers = num_freeze_layers
        self.dataset_pretrained_model_chooser = dataset_pretrained_model_chooser

        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if "r3d18" in dataset_pretrained_model_chooser:
                weights = R3D_18_Weights.DEFAULT
                self.model = r3d_18(weights=weights)
            if self.num_freeze_layers > 0:
                self.freeze_layers()

        ############# Fully Connected Layers ############# 
        num_features = self.model.fc.in_features
        fc_layers_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_task_i = nn.Linear(num_features, task_classes)
            fc_layers_per_tasks.append([str(task_id), fc_task_i])        
        self.fc = nn.ModuleDict(fc_layers_per_tasks)

        for m in self.modules():
            if isinstance(m, nn.Linear):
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
        block_1 = block(
            num_tasks=self.num_tasks,
            sigma=self.sigma,
            device=self.device,
            in_planes=self.in_planes, 
            out_planes=out_planes, 
            conv_builder=conv_builder, 
            stride=stride, 
            downsample=downsample
        )
        layers.append(block_1)

        self.in_planes = out_planes * block.expansion
        for i in range(1, blocks):
            block_i = block(
                num_tasks=self.num_tasks,
                sigma=self.sigma,
                device=self.device,
                in_planes=self.in_planes, 
                out_planes=out_planes, 
                conv_builder=conv_builder
            )
            layers.append(block_i)

        return TaskSequential(*layers)
    
    def freeze_layers(self):
        layers_to_freeze = [
            self.model.stem,
            self.model.layer1,
            self.model.layer2,
            self.model.layer3,
            self.model.layer4
        ]
        for layer in layers_to_freeze[:self.num_freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, task = x
        x = self.model.stem(x)
        x = self.model.layer1(x)
        #x = self.task_router1((x, task))
        x = self.model.layer2(x)
        #x = self.task_router2((x, task))
        x = self.layer3(x, task)
        #x = self.task_router3((x, task))
        x = self.layer4(x, task)
        #x = self.task_router4((x, task))
        x = self.model.avgpool(x)
        x = x.flatten(1)
        x = self.fc[str(task)](x)
        x = (x, task)
        return x
    
#######################################################################################################################################################
#######################################################################################################################################################

# class MaTLPretrainedResnetVideo(nn.Module):
#     def __init__(
#             self,
#             task_outputs: dict,
#             sigma: float,
#             device: torch.device,
#             dataset_pretrained_model_chooser: str,
#             pretrained_model_path: str,
#             frames_per_clip: int=32,
#             num_freeze_layers: int=3
#         ) -> None:
#         super().__init__()
        
#         self.task_outputs = task_outputs
#         self.num_tasks = len(list(task_outputs.keys()))
#         self.sigma = sigma
#         self.frames_per_clip = frames_per_clip
        
#         self.device = device
#         self.num_freeze_layers = num_freeze_layers
#         self.dataset_pretrained_model_chooser = dataset_pretrained_model_chooser

#         if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
#             if "r3d18" in dataset_pretrained_model_chooser:
#                 weights = R3D_18_Weights.DEFAULT
#                 self.model = r3d_18(weights=weights)
#             elif "r2plus1d18" in dataset_pretrained_model_chooser:
#                 weights = R2Plus1D_18_Weights.DEFAULT
#                 self.model = r2plus1d_18(weights=weights)
#             else:
#                 print("Wrong input for dataset_pretrained_model_chooser")
#                 sys.exit()
#         elif "pretrained_UCF101" in dataset_pretrained_model_chooser:
#             self.model = ResNet(
#                 block=BasicBlock, 
#                 conv_makers=[Convolution3D] * 4, 
#                 layers=[2, 2, 2, 2], 
#                 stem=BasicStem, 
#                 num_classes=101
#             )
#             #self.model = generate_model(model_depth=18, num_classes=101)
#             checkpoint = torch.load(pretrained_model_path, map_location=self.device)
#             self.model.load_state_dict(checkpoint)
#         elif "IsoGD" in dataset_pretrained_model_chooser:
#             print("IsoGD pretrained model not available yet")
#         else:
#             print("Dataset not supported")
#             sys.exit()
        
#         if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
#             if self.num_freeze_layers > 0:
#                 self.freeze_layers()
         
#         #self.task_router1 = TaskRouter(num_tasks=self.num_tasks, num_channels=64, sigma=self.sigma, frames_per_clip=self.frames_per_clip, device=self.device)
#         #self.task_router2 = TaskRouter(num_tasks=self.num_tasks, num_channels=128, sigma=self.sigma, frames_per_clip=self.frames_per_clip, device=self.device)
#         self.task_router3 = TaskRouter(num_tasks=self.num_tasks, num_channels=256, sigma=self.sigma, frames_per_clip=self.frames_per_clip, device=self.device)
#         self.task_router4 = TaskRouter(num_tasks=self.num_tasks, num_channels=512, sigma=self.sigma, frames_per_clip=self.frames_per_clip, device=self.device)
         
#         num_features = self.model.fc.in_features
#         fc_layers_per_tasks = []
#         for task_id, task_classes in task_outputs.items():
#             fc_task_i = nn.Linear(num_features, task_classes)
#             fc_layers_per_tasks.append([str(task_id), fc_task_i])        
#         self.fc = nn.ModuleDict(fc_layers_per_tasks)

#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.normal_(m.weight, 0, 0.01)
#                 nn.init.constant_(m.bias, 0)
        
#     def freeze_layers(self):
#         layers_to_freeze = [
#             self.model.stem,
#             self.model.layer1,
#             self.model.layer2,
#             self.model.layer3,
#             self.model.layer4
#         ]
#         for layer in layers_to_freeze[:self.num_freeze_layers]:
#             for param in layer.parameters():
#                 param.requires_grad = False
#         return None

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x, task = x
#         x = self.model.stem(x)
#         x = self.model.layer1(x)
#         #x = self.task_router1((x, task))
#         x = self.model.layer2(x)
#         #x = self.task_router2((x, task))
#         x = self.model.layer3(x)
#         x = self.task_router3((x, task))
#         x = self.model.layer4(x)
#         x = self.task_router4((x, task))
#         x = self.model.avgpool(x)
#         x = x.flatten(1)
#         x = self.fc[str(task)](x)
#         x = (x, task)
#         return x

#######################################################################################################################################################
###                       Many Task Learning with Task Routing Custom Implementation by Konstantinos Spathis                                ### end ### 
#######################################################################################################################################################