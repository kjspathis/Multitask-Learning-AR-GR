############################################################################################################################################################
###            Implementation of cross-stitch networks https://paperswithcode.com/paper/cross-stitch-networks-for-multi-task-learning                    ###
###                    according to https://github.com/helloyide/Cross-stitch-Networks-for-Multi-task-Learning/tree/master                     ### start ###
############################################################################################################################################################

# import tensorflow as tf
# import tensorflow.contrib as contrib

# def apply_cross_stitch_tf(input1, input2):
#     input1_reshaped = contrib.layers.flatten(input1)
#     input2_reshaped = contrib.layers.flatten(input2)
#     input = tf.concat((input1_reshaped, input2_reshaped), axis=1)

#     # initialize with identity matrix
#     cross_stitch = tf.get_variable("cross_stitch", shape=(input.shape[1], input.shape[1]), dtype=tf.float32,
#                                    collections=['cross_stitches', tf.GraphKeys.GLOBAL_VARIABLES],
#                                    initializer=tf.initializers.identity())
#     output = tf.matmul(input, cross_stitch)

#     # need to call .value to convert Dimension objects to normal value
#     input1_shape = list(-1 if s.value is None else s.value for s in input1.shape)
#     input2_shape = list(-1 if s.value is None else s.value for s in input2.shape)
#     output1 = tf.reshape(output[:, :input1_reshaped.shape[1]], shape=input1_shape)
#     output2 = tf.reshape(output[:, input1_reshaped.shape[1]:], shape=input2_shape)
#     return output1, output2

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class CrossStitchModule(nn.Module):
#     def __init__(self, input1, input2):
#         super(CrossStitchModule, self).__init__()
#         self.input1_reshaped = input1.view(input1.size(0), -1)
#         self.input2_reshaped = input2.view(input2.size(0), -1)
#         self.input_size = self.input1_reshaped.size(1) + self.input2_reshaped.size(1)

#         # Initialize with an identity matrix
#         self.cross_stitch = nn.Parameter(torch.eye(self.input_size))
#         self.register_parameter("cross_stitch", self.cross_stitch)

#     def forward(self, input1, input2):
#         input = torch.cat((self.input1_reshaped, self.input2_reshaped), dim=1)
#         output = torch.mm(input, self.cross_stitch)

#         input1_shape = input1.size()
#         input2_shape = input2.size()
#         output1 = output[:, :self.input1_reshaped.size(1)].view(input1_shape)
#         output2 = output[:, self.input1_reshaped.size(1):].view(input2_shape)

#         return output1, output2

# input1 = torch.randn(8, 3, 32, 196, 196)  # Example input shapes, change them as needed
# input2 = torch.randn(8, 3, 32, 196, 196)
# cross_stitch_module = CrossStitchModule(input1, input2)
# output1, output2 = cross_stitch_module(input1, input2)

# print(output1.shape)
# print(output2.shape)

############################################################################################################################################################
###            Implementation of cross-stitch networks https://paperswithcode.com/paper/cross-stitch-networks-for-multi-task-learning                    ###
###                    according to https://github.com/helloyide/Cross-stitch-Networks-for-Multi-task-Learning/tree/master                       ### end ###
############################################################################################################################################################

############################################################################################################################################################
###            Implementation of cross-stitch networks https://paperswithcode.com/paper/cross-stitch-networks-for-multi-task-learning                    ###
###               according to https://github.com/SimonVandenhende/Multi-Task-Learning-PyTorch/blob/master/models/cross_stitch.py              ### start ###
############################################################################################################################################################
# class CrossStitchUnit(nn.Module):
#     def __init__(
#             self, 
#             tasks, 
#             num_channels, 
#             alpha, 
#             beta
#         ):
#         super(CrossStitchUnit, self).__init__()
#         #self.cross_stitch_unit = nn.ModuleDict({t: nn.ModuleDict({t: ChannelWiseMultiply(num_channels) for t in tasks}) for t in tasks})
#         self.cross_stitch_unit = nn.ModuleDict({str(t): nn.ModuleDict({str(t): ChannelWiseMultiply(num_channels) for t in tasks}) for t in tasks})

        
#         for t_i in tasks:
#             for t_j in tasks:
#                 if t_i == t_j:
#                     self.cross_stitch_unit[t_i][t_j].init_value(alpha)
#                 else:
#                     self.cross_stitch_unit[t_i][t_j].init_value(beta)

#     def forward(self, task_features):
#         out = {}
#         for t_i in task_features.keys():
#             prod = torch.stack([self.cross_stitch_unit[t_i][t_j](task_features[t_j]) for t_j in task_features.keys()])
#             out[t_i] = torch.sum(prod, dim=0)
#         return out


# class CrossStitchNetwork(nn.Module):
#     """ 
#         Implementation of cross-stitch networks.
#         We insert a cross-stitch unit, to combine features from the task-specific backbones
#         after every stage.
       
#         Argument: 
#             backbone: 
#                 nn.ModuleDict object which contains pre-trained task-specific backbones.
#                 {task: backbone for task in p.TASKS.NAMES}
        
#             heads: 
#                 nn.ModuleDict object which contains the task-specific heads.
#                 {task: head for task in p.TASKS.NAMES}
        
#             stages: 
#                 list of stages where we instert a cross-stitch unit between the task-specific backbones.
#                 Note: the backbone modules require a method 'forward_stage' to get feature representations
#                 at the respective stages.
        
#             channels: 
#                 dict which contains the number of channels in every stage
        
#             alpha, beta: 
#                 floats for initializing cross-stitch units (see paper)
        
#     """
#     def __init__(
#             self, 
#             p, 
#             backbone: nn.ModuleDict, 
#             heads: nn.ModuleDict, 
#             stages: list, 
#             channels: dict, 
#             alpha: float, 
#             beta: float
#         ):
#         super(CrossStitchNetwork, self).__init__()

#         # Tasks, backbone and heads
#         self.tasks = p.TASKS.NAMES
#         self.backbone = backbone
#         self.heads = heads
#         self.stages = stages

#         # Cross-stitch units
#         self.cross_stitch = nn.ModuleDict({stage: CrossStitchUnit(self.tasks, channels[stage], alpha, beta) for stage in stages})


#     def forward(self, x):
#         img_size = x.size()[-2:]
#         x = {task: x for task in self.tasks} # Feed as input to every single-task network

#         # Backbone
#         for stage in self.stages:
    
#             # Forward through next stage of task-specific network
#             for task in self.tasks:
#                 x[task] = self.backbone[task].forward_stage(x[task], stage)
            
#             # Cross-stitch the task-specific features
#             x = self.cross_stitch[stage](x)

#         # Task-specific heads
#         out = {task: self.heads[task](x[task]) for task in self.tasks}
#         out = {task: F.interpolate(out[task], img_size, mode='bilinear') for task in self.tasks} 

#         return out

################################################### Customized ###################################################

# Authors: Simon Vandenhende
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Optional, Tuple, Union

from dataloaders.multitask.task_routing import IgnoreTaskRouting, StaticTaskRouting, LearnedTaskRouting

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
        
        self.cross_stitch_unit = nn.ModuleDict({str(t): nn.ModuleDict({str(t): ChannelWiseMultiply(num_channels) for t in tasks}) for t in tasks})
        
        for t_i in tasks:
            for t_j in tasks:
                if t_i == t_j:
                    self.cross_stitch_unit[str(t_i)][str(t_j)].init_value(alpha_same)
                else:
                    self.cross_stitch_unit[str(t_i)][str(t_j)].init_value(alpha_diff)

    def forward(self, task_features):
        out = {}
        for t_i in task_features.keys():
            prod = torch.stack([self.cross_stitch_unit[str(t_i)][str(t_j)](task_features[str(t_j)]) for t_j in task_features.keys()])
            out[str(t_i)] = torch.sum(prod, dim=0)
        return out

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

class CrossStitchResNetVideo(nn.Module):
    def __init__(
            self, 
            task_outputs,
            block, 
            conv_makers, 
            layers, 
            alpha: float, 
            beta: float
        ):
        super(CrossStitchResNetVideo, self).__init__()

        self.task_outputs = task_outputs
        self.num_tasks = len(task_outputs)

        self.in_channels = 3
        self.in_planes = [64 for _ in range(self.num_tasks)]

        stem_layers_per_tasks = []
        for task_id, _ in task_outputs.items():
            stem_layer_task_i = nn.Sequential(
                nn.Conv3d(in_channels=3, out_channels=64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
                nn.BatchNorm3d(64),
                nn.ReLU(inplace=True)
            )
            stem_layers_per_tasks.append([str(task_id), stem_layer_task_i])
        self.stem = nn.ModuleDict(stem_layers_per_tasks)

        layer_1_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_1_task_i = self.make_layer(task_id, block, conv_makers[0], 64, layers[0], stride=1)
            layer_1_per_tasks.append([str(task_id), layer_1_task_i])
        self.layer_1 = nn.ModuleDict(layer_1_per_tasks)

        self.cross_stich_1 = CrossStitchUnit(self.task_outputs, 64, alpha, beta)

        layer_2_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_2_task_i = self.make_layer(task_id, block, conv_makers[1], 128, layers[1], stride=2)
            layer_2_per_tasks.append([str(task_id), layer_2_task_i])
        self.layer_2 = nn.ModuleDict(layer_2_per_tasks)
        
        self.cross_stich_2 = CrossStitchUnit(self.task_outputs, 128, alpha, beta)

        layer_3_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_3_task_i = self.make_layer(task_id, block, conv_makers[2], 256, layers[2], stride=2)
            layer_3_per_tasks.append([str(task_id), layer_3_task_i])
        self.layer_3 = nn.ModuleDict(layer_3_per_tasks)

        self.cross_stich_3 = CrossStitchUnit(self.task_outputs, 256, alpha, beta)

        layer_4_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_4_task_i = self.make_layer(task_id, block, conv_makers[3], 512, layers[3], stride=2)
            layer_4_per_tasks.append([str(task_id), layer_4_task_i])
        self.layer_4 = nn.ModuleDict(layer_4_per_tasks)

        self.cross_stich_4 = CrossStitchUnit(self.task_outputs, 512, alpha, beta)

        avgpool_per_tasks = []
        for task_id, _ in task_outputs.items():
            avgpool_task_i = nn.Sequential(
                nn.AdaptiveAvgPool3d((1, 1, 1)),
                Flatten()
            )
            avgpool_per_tasks.append([str(task_id), avgpool_task_i])
        self.avgpool = nn.ModuleDict(avgpool_per_tasks)

        fc_layers_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_task_i = nn.Linear(512 * block.expansion, task_classes)
            fc_layers_per_tasks.append([str(task_id), fc_task_i])        
        self.fc = nn.ModuleDict(fc_layers_per_tasks)

        # init weights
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

    def make_layer(self, task: int, block: BasicBlock, conv_builder: Convolution3D, out_planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None

        if stride != 1 or self.in_planes[task] != out_planes * block.expansion:
            ds_stride = conv_builder.get_downsample_stride(stride)
            downsample = nn.Sequential(
                nn.Conv3d(self.in_planes[task], out_planes * block.expansion, kernel_size=1, stride=ds_stride, bias=False),
                nn.BatchNorm3d(out_planes * block.expansion),
                nn.MaxPool3d(kernel_size=1, stride=ds_stride, padding=0)
            )
        layers = []
        block_1 = block(in_planes=self.in_planes[task], out_planes=out_planes, conv_builder=conv_builder, stride=stride, downsample=downsample)
        layers.append(block_1)

        self.in_planes[task] = out_planes * block.expansion
        for i in range(1, blocks):
            block_i = block(in_planes=self.in_planes[task], out_planes=out_planes, conv_builder=conv_builder)
            layers.append(block_i)

        return nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        
        task_to_video_in, task_to_label = {}, {}
        for task, (x, y) in input.items():
            task_to_video_in[str(task)] = x
            task_to_label[str(task)] = y
                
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
        
        tasks, xs = [], []
        for task, x in task_to_video_4_cs.items():
            x = self.avgpool[task](x)
            x = x.flatten(1)
            x = self.fc[task](x)
            tasks.append(task)
            xs.append(x)
        task_to_video_out = dict(zip(tasks, xs))
        
        output = {}
        for task, x in task_to_video_out.items():
            y = task_to_label[task]
            output[int(task)] = (x, y)
        
        return output

############################################################################################################################################################
###            Implementation of cross-stitch networks https://paperswithcode.com/paper/cross-stitch-networks-for-multi-task-learning                    ###
###               according to https://github.com/SimonVandenhende/Multi-Task-Learning-PyTorch/blob/master/models/cross_stitch.py                ### end ###
############################################################################################################################################################

############################################################################################################################################################
###            Implementation of cross-stitch networks https://paperswithcode.com/paper/cross-stitch-networks-for-multi-task-learning                    ###
###                       according to https://github.com/williamscott701/Cross-SEAN/blob/main/Cross-SEAN/model.py                             ### start ###
############################################################################################################################################################

# def _linear(in_sz, out_sz, unif):
    
#     l = nn.Linear(in_sz, out_sz)
#     torch.nn.init.weight_init.xavier_uniform(l.weight.data)
#     return l

# def apply_cross_stitch(input_1, input_2):
#     input_ = torch.cat((input_1, input_2), dim=1).cuda()
    
#     cross_stitch = _linear(input_.shape[1], input_.shape[1], 1.0).cuda()
    
#     out = cross_stitch(input_).cuda()
    
#     output1 = torch.reshape(out[:, :input_1.shape[1]], input_1.shape)
#     output2 = torch.reshape(out[:, input_1.shape[1]:], input_2.shape)
    
#     return output1, output2

# def apply_cross_stitch(input_1, input_2):
#     input_ = torch.cat((input_1, input_2), dim=1).cuda()
    
#     #cross_stitch = _linear(input_.shape[1], input_.shape[1], 1.0).cuda()
    
#     cross_stitch = nn.Linear(input_.shape[1], input_.shape[1])
#     torch.nn.init.xavier_uniform_(cross_stitch.weight.data)
#     cross_stitch = cross_stitch.cuda()
    
#     out = cross_stitch(input_).cuda()
    
#     output1 = torch.reshape(out[:, :input_1.shape[1]], input_1.shape)
#     output2 = torch.reshape(out[:, input_1.shape[1]:], input_2.shape)
    
#     return output1, output2

############################################################################################################################################################
###            Implementation of cross-stitch networks https://paperswithcode.com/paper/cross-stitch-networks-for-multi-task-learning                    ###
###                       according to https://github.com/williamscott701/Cross-SEAN/blob/main/Cross-SEAN/model.py                               ### end ###
############################################################################################################################################################
