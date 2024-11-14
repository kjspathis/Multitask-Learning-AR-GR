import torch
import math
import torch.nn as nn
from typing import Union, Tuple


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
        out = {}
        for t_i in task_features.keys():
            prods = []
            for t_j in task_features.keys():
                prods.append(self.cross_stitch_unit[t_i][t_j](task_features[t_j]))
            out[t_i] = torch.sum(torch.stack(prods), dim=0)
            # prod = torch.stack([self.cross_stitch_unit[str(t_i)][str(t_j)](task_features[str(t_j)]) for t_j in task_features.keys()])
            # out[str(t_i)] = torch.sum(prod, dim=0)
        return out


##############################################################################################################
# Authors: Konstantinos Spathis
# Licensed under NTUA

class Convolution3D(nn.Conv3d):
    def __init__(
            self, 
            in_planes: int, 
            out_planes: int, 
            kernel_size : Union[int,Tuple] = (3, 3, 3), 
            stride: Union[int,Tuple] = (1, 1, 1),
            padding: Union[int,Tuple] = (1, 1, 1), 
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

class CrossStitchC3D(nn.Module):
    def __init__(
            self,
            task_outputs,
            alpha_same, 
            alpha_diff
            ) -> None:
        super(CrossStitchC3D, self).__init__()

        self.task_outputs = task_outputs
        self.num_tasks = len(list(task_outputs.keys()))

        self.in_channels = 3
        
        layer_1_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_1_task_i = nn.Sequential(
                Convolution3D(in_planes=self.in_channels, out_planes=64),
                nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
            )
            layer_1_per_tasks.append([str(task_id), layer_1_task_i])
        self.layer_1 = nn.ModuleDict(layer_1_per_tasks)

        self.cross_stich_1 = CrossStitchUnit(self.num_tasks, 64, alpha_same, alpha_diff)

        layer_2_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_2_task_i = nn.Sequential(
                Convolution3D(in_planes=64, out_planes=128),
                nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
            )
            layer_2_per_tasks.append([str(task_id), layer_2_task_i])
        self.layer_2 = nn.ModuleDict(layer_2_per_tasks)
        
        self.cross_stich_2 = CrossStitchUnit(self.num_tasks, 128, alpha_same, alpha_diff)

        layer_3_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_3_task_i = nn.Sequential(
                Convolution3D(in_planes=128, out_planes=256),
                Convolution3D(in_planes=256, out_planes=256),
                nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
            )
            layer_3_per_tasks.append([str(task_id), layer_3_task_i])
        self.layer_3 = nn.ModuleDict(layer_3_per_tasks)

        self.cross_stich_3 = CrossStitchUnit(self.num_tasks, 256, alpha_same, alpha_diff)

        layer_4_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_4_task_i = nn.Sequential(
                Convolution3D(in_planes=256, out_planes=512),
                Convolution3D(in_planes=512, out_planes=512),
                nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
            )
            layer_4_per_tasks.append([str(task_id), layer_4_task_i])
        self.layer_4 = nn.ModuleDict(layer_4_per_tasks)
        
        self.cross_stich_4 = CrossStitchUnit(self.num_tasks, 512, alpha_same, alpha_diff)

        layer_5_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_5_task_i = nn.Sequential(
                Convolution3D(in_planes=512, out_planes=512),
                Convolution3D(in_planes=512, out_planes=512),
                nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
            )
            layer_5_per_tasks.append([str(task_id), layer_5_task_i])
        self.layer_5 = nn.ModuleDict(layer_5_per_tasks)
        
        self.cross_stich_5 = CrossStitchUnit(self.num_tasks, 512, alpha_same, alpha_diff)

        # out_dim = 16384
        out_dim = 9216
        layer_output_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            layer_output_task_i = nn.Sequential(
                nn.Linear(in_features=out_dim, out_features=4096),
                nn.Linear(in_features=4096, out_features=task_classes),
                nn.Softmax(dim=1)
            )
            layer_output_per_tasks.append([str(task_id), layer_output_task_i])
        self.layer_output = nn.ModuleDict(layer_output_per_tasks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        
        # Option 1 : inputs : x, task = input
        x, x_task = inputs
        task_to_video_in = {}
        for task_id in range(self.num_tasks):
            task_to_video_in[str(task_id)] = x

        # Option 2 : inputs : {task_id: (x, y)} for task_id in range(num_tasks)
        # task_to_video_in, task_to_label = {}, {}
        # for task, (x, y) in inputs.items():
        #     task_to_video_in[str(task)] = x
        #     task_to_label[str(task)] = y
                
        tasks, xs = [], []
        for task, x in task_to_video_in.items():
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
            x = self.layer_5[task](x)
            tasks.append(task)
            xs.append(x)
        task_to_video_5 = dict(zip(tasks, xs))
                
        task_to_video_5_cs = self.cross_stich_5(task_to_video_5)

        # Option 1 : inputs : x, task = input
        video_out = task_to_video_5_cs[str(x_task)]
        video_out = video_out.flatten(1)
        video_out = self.layer_output[str(x_task)](video_out)
        outputs = (video_out, x_task)

        # Option 2 : inputs : {task_id: (x, y)} for task_id in range(num_tasks)
        # tasks, xs = [], []
        # for task, x in task_to_video_4_cs.items():
        #     x = self.avgpool[task](x)
        #     x = x.flatten(1)
        #     x = self.fc[task](x)
        #     tasks.append(task)
        #     xs.append(x)
        # task_to_video_out = dict(zip(tasks, xs))

        # outputs = {}
        # for task, x in task_to_video_out.items():
        #     y = task_to_label[task]
        #     outputs[int(task)] = (x, y)
        
        return outputs