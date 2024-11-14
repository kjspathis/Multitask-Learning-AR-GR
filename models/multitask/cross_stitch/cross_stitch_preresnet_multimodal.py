import copy
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import r3d_18, R3D_18_Weights, r2plus1d_18, R2Plus1D_18_Weights
from typing import Callable, List, Optional, Sequence, Tuple, Union

# Authors: Simon Vandenhende
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)

class ChannelWiseMultiply(nn.Module):
    def __init__(self, num_channels):
        super(ChannelWiseMultiply, self).__init__()
        self.param = nn.Parameter(torch.FloatTensor(num_channels), requires_grad=True)

    def init_value(self, value):
        with torch.no_grad():
            self.param.data.fill_(value)

    def forward(self, x):
        return torch.mul(input=self.param.view(1, -1, 1, 1, 1), other=x)

class CrossStitchUnit(nn.Module):
    def __init__(
            self, 
            tasks, 
            num_channels, 
            alpha_same, 
            alpha_diff
        ):
        super(CrossStitchUnit, self).__init__()
        
        self.cross_stitch_unit = nn.ModuleDict({str(t): nn.ModuleDict({str(t): ChannelWiseMultiply(num_channels) for t in range(tasks)}) for t in range(tasks)})
        
        for t_i in range(tasks):
            for t_j in range(tasks):
                if t_i == t_j:
                    self.cross_stitch_unit[str(t_i)][str(t_j)].init_value(alpha_same)
                else:
                    self.cross_stitch_unit[str(t_i)][str(t_j)].init_value(alpha_diff)

    def forward(self, task_features):
        # out = {}
        # for t_i in task_features.keys():
        #     prod = torch.stack([self.cross_stitch_unit[str(t_i)][str(t_j)](task_features[str(t_j)]) for t_j in task_features.keys()])
        #     out[str(t_i)] = torch.sum(prod, dim=0)
        out = {}
        for t_i in task_features.keys():
            prods = []
            for t_j in task_features.keys():
                prods.append(self.cross_stitch_unit[t_i][t_j](task_features[t_j]))
            out[t_i] = torch.sum(torch.stack(prods), dim=0)
        return out

# class CrossStitchLayer(nn.Module):
#     def __init__(
#             self, 
#             tasks, 
#             num_channels, 
#             alpha_same, 
#             alpha_diff
#         ):
#         super(CrossStitchLayer, self).__init__()
        
#         self.alphas = nn.ModuleDict({str(t): nn.ModuleDict({str(t): ChannelWiseMultiply(num_channels) for t in tasks}) for t in tasks})
        
#         for task_i in tasks:
#             for task_j in tasks:
#                 if task_i == task_j:
#                     self.param = nn.Parameter(torch.FloatTensor(num_channels), requires_grad=True)
#                     self.cross_stitch_unit[str(t_i)][str(t_j)].init_value(alpha_same)
#                 else:
#                     self.cross_stitch_unit[str(t_i)][str(t_j)].init_value(alpha_diff)

#     def forward(self, task_layers):
#         out = {}
#         for t_i in task_layers.keys():
#             prod = torch.stack([self.cross_stitch_unit[str(t_i)][str(t_j)](task_layers[str(t_j)]) for t_j in task_layers.keys()])
#             out[str(t_i)] = torch.sum(prod, dim=0)
#         return out

#TODO: DATE 1114 Need fix
class CrossStitchLayer2Tasks(nn.Module):
    def __init__(
            self,
            tasks, 
            num_channels, 
            alpha_same, 
            alpha_diff
        ) -> None:
        super(CrossStitchLayer2Tasks, self).__init__()
        
        self.tasks = tasks
        alpha_same_init = alpha_same * torch.ones(1, num_channels, 1, 1, 1) 
        self.alpha_same = nn.Parameter(data=alpha_same_init, requires_grad=True)

        alpha_diff_init = alpha_diff * torch.ones(1, num_channels, 1, 1, 1)
        self.alpha_diff = nn.Parameter(data=alpha_diff_init, requires_grad=True)

    def forward(self, task_layers):
        out = {}
        for task, layer in task_layers.items():
            prods = []
            for task_i in range(0,len(self.tasks)):
                if task == self.tasks[task_i]:
                    prod = self.alpha_same * layer
                    prods.append(prod)
                else:
                    prod = self.alpha_diff * layer
                    prods.append(prod)
        return task_layers

##############################################################################################################
# Authors: Konstantinos Spathis
# Licensed under NTUA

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

class CrossStitchPretrainedResNetVideoMultimodal(nn.Module):
    def __init__(
            self, 
            task_outputs,
            alpha_same, 
            alpha_diff,
            device,
            dataset_pretrained_model_chooser,
            pretrained_model_path,
            num_freeze_layers=3, 
            fusion_method: str = "average"
        ):
        super(CrossStitchPretrainedResNetVideoMultimodal, self).__init__()

        self.task_outputs = task_outputs
        self.num_tasks = len(list(task_outputs.keys()))

        self.in_channels = 3
        self.in_planes = [64 for _ in range(self.num_tasks)]

        self.device = device
        self.num_freeze_layers = num_freeze_layers
        self.dataset_pretrained_model_chooser = dataset_pretrained_model_chooser
        self.fusion_method = fusion_method

        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if "r3d18" in dataset_pretrained_model_chooser:
                weights = R3D_18_Weights.DEFAULT
                ##############  RGB  ##############
                self.model_rgb = r3d_18(weights=weights)
                num_features = self.model_rgb.fc.in_features
                self.model_rgb.fc = nn.Linear(num_features, task_outputs[0])

                ##############  Depth  ##############
                self.model_depth = r3d_18(weights=weights)
                num_features = self.model_depth.fc.in_features
                self.model_depth.fc = nn.Linear(num_features, task_outputs[1])  

        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if self.num_freeze_layers > 0:
                self.freeze_layers()

        stem_layers_per_tasks = [
            ["0", self.model_rgb.stem], 
            ["1", self.model_depth.stem]
        ]
        self.stem = nn.ModuleDict(stem_layers_per_tasks)
        
        layer_1_per_tasks = [
            ["0", self.model_rgb.layer1],
            ["1", self.model_depth.layer1]
        ]
        self.layer_1 = nn.ModuleDict(layer_1_per_tasks)

        self.cross_stich_1 = CrossStitchUnit(self.num_tasks, 64, alpha_same, alpha_diff)

        layer_2_per_tasks = [
            ["0", self.model_rgb.layer2],
            ["1", self.model_depth.layer2]
        ]
        self.layer_2 = nn.ModuleDict(layer_2_per_tasks)

        self.cross_stich_2 = CrossStitchUnit(self.num_tasks, 128, alpha_same, alpha_diff)

        layer_3_per_tasks = [
            ["0", self.model_rgb.layer3],
            ["1", self.model_depth.layer3]
        ]
        self.layer_3 = nn.ModuleDict(layer_3_per_tasks)

        self.cross_stich_3 = CrossStitchUnit(self.num_tasks, 256, alpha_same, alpha_diff)

        layer_4_per_tasks = [
            ["0", self.model_rgb.layer4],
            ["1", self.model_depth.layer4]
        ]
        self.layer_4 = nn.ModuleDict(layer_4_per_tasks)

        self.cross_stich_4 = CrossStitchUnit(self.num_tasks, 512, alpha_same, alpha_diff)

        avgpool_per_tasks = [
            ["0", self.model_rgb.avgpool],
            ["1", self.model_depth.avgpool]
        ]
        self.avgpool = nn.ModuleDict(avgpool_per_tasks)
        
        num_features_rgb = self.model_rgb.fc.in_features
        num_features_depth = self.model_depth.fc.in_features
        fc_layers_per_tasks = [
            ["0", nn.Linear(num_features_rgb, task_outputs[0])],
            ["1", nn.Linear(num_features_depth, task_outputs[1])]
        ]
        self.fc = nn.ModuleDict(fc_layers_per_tasks)

    def freeze_layers(self):
        ##############  RGB  ##############
        layers_to_freeze_rgb = [
            self.model_rgb.stem,
            self.model_rgb.layer1,
            self.model_rgb.layer2,
            self.model_rgb.layer3,
            self.model_rgb.layer4
        ]
        for layer in layers_to_freeze_rgb[:self.num_freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False

        ##############  Depth  ##############
        layers_to_freeze_depth = [
            self.model_depth.stem,
            self.model_depth.layer1,
            self.model_depth.layer2,
            self.model_depth.layer3,
            self.model_depth.layer4
        ]
        for layer in layers_to_freeze_depth[:self.num_freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False
        return None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        
        if self.training:
            # batch = [videos, tasks]
            x, x_task = inputs
            task_to_video_in = {"0": x, "1": x}

            tasks, xs = [], []
            for task, x in task_to_video_in.items():
                x = self.stem[task](x)
                x = self.layer_1[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_1 = dict(zip(tasks, xs))
            
            task_to_video_1_cs = self.cross_stich_1(task_to_video_1)
            
            tasks, xs = [], []
            for task, x in task_to_video_1_cs.items():
            #for task, x in task_to_video_1.items():
                x = self.layer_2[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_2 = dict(zip(tasks, xs))
                    
            task_to_video_2_cs = self.cross_stich_2(task_to_video_2)
            
            tasks, xs = [], []
            for task, x in task_to_video_2_cs.items():
            #for task, x in task_to_video_2.items():
                x = self.layer_3[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_3 = dict(zip(tasks, xs))
            
            task_to_video_3_cs = self.cross_stich_3(task_to_video_3)
            
            tasks, xs = [], []
            for task, x in task_to_video_3_cs.items():
                x = self.layer_4[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_4 = dict(zip(tasks, xs))
                    
            task_to_video_4_cs = self.cross_stich_4(task_to_video_4)
                    
            video_out = task_to_video_4_cs[str(x_task)]
            video_out = self.avgpool[str(x_task)](video_out)
            video_out = video_out.flatten(1)
            video_out = self.fc[str(x_task)](video_out)
            outputs = (video_out, x_task)

        else:
            # batch = [rgb_videos, depth_videos]
            rgb_video, depth_video = inputs

            ###################################
            ##############  RGB  ##############
            ###################################
            task_to_video_in = {"0": rgb_video, "1": rgb_video}

            tasks, xs = [], []
            for task, x in task_to_video_in.items():
                x = self.stem[task](x)
                x = self.layer_1[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_1 = dict(zip(tasks, xs))

            task_to_video_1_cs = self.cross_stich_1(task_to_video_1)

            tasks, xs = [], []
            for task, x in task_to_video_1_cs.items():
                x = self.layer_2[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_2 = dict(zip(tasks, xs))

            task_to_video_2_cs = self.cross_stich_2(task_to_video_2)

            tasks, xs = [], []
            for task, x in task_to_video_2_cs.items():
                x = self.layer_3[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_3 = dict(zip(tasks, xs))

            task_to_video_3_cs = self.cross_stich_3(task_to_video_3)

            tasks, xs = [], []
            for task, x in task_to_video_3_cs.items():
                x = self.layer_4[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_4 = dict(zip(tasks, xs))

            task_to_video_4_cs = self.cross_stich_4(task_to_video_4)

            video_out_rgb = task_to_video_4_cs["0"]
            video_out_rgb = self.avgpool["0"](video_out_rgb)
            video_out_rgb = video_out_rgb.flatten(1)
            video_out_rgb = self.fc["0"](video_out_rgb)
            
            #####################################
            ##############  Depth  ##############
            #####################################
            task_to_video_in = {"0": depth_video, "1": depth_video}

            tasks, xs = [], []
            for task, x in task_to_video_in.items():
                x = self.stem[task](x)
                x = self.layer_1[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_1 = dict(zip(tasks, xs))

            task_to_video_1_cs = self.cross_stich_1(task_to_video_1)

            tasks, xs = [], []
            for task, x in task_to_video_1_cs.items():
                x = self.layer_2[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_2 = dict(zip(tasks, xs))

            task_to_video_2_cs = self.cross_stich_2(task_to_video_2)

            tasks, xs = [], []
            for task, x in task_to_video_2_cs.items():
                x = self.layer_3[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_3 = dict(zip(tasks, xs))

            task_to_video_3_cs = self.cross_stich_3(task_to_video_3)

            tasks, xs = [], []
            for task, x in task_to_video_3_cs.items():
                x = self.layer_4[task](x)
                tasks.append(task)
                xs.append(x)
            task_to_video_4 = dict(zip(tasks, xs))

            task_to_video_4_cs = self.cross_stich_4(task_to_video_4)

            video_out_depth = task_to_video_4_cs["1"]
            video_out_depth = self.avgpool["1"](video_out_depth)
            video_out_depth = video_out_depth.flatten(1)
            video_out_depth = self.fc["1"](video_out_depth)

            ### Average the outputs of RGB and Depth ###
            if self.fusion_method == "average":
                outputs = (video_out_rgb + video_out_depth) / 2.0
            
            ### Maximum the outputs of RGB and Depth ###
            #outputs = torch.max(video_out_rgb, video_out_depth)

        return outputs
    