import torch.nn as nn
from typing import Union, Tuple

from dataloaders.multitask.task_routing import IgnoreTaskRouting, StaticTaskRouting, LearnedTaskRouting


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

class C3DLWS(nn.Module):
    def __init__(
            self,
            task_outputs, 
            num_modules
        ):
        super(C3DLWS, self).__init__()
        self.in_channels = 3
        self.task_outputs = task_outputs
        self.num_tasks = len(list(task_outputs.keys())) 

        layer_1_modules = []
        for _ in range(num_modules):
            layer_1_module_i = nn.Sequential(
                Convolution3D(in_planes=self.in_channels, out_planes=64),
                nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
            )
            layer_1_modules.append(layer_1_module_i)
        self.layer_1 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_1_modules)

        layer_2_modules = []
        for _ in range(num_modules):
            layer_2_module_i = nn.Sequential(
                Convolution3D(in_planes=64, out_planes=128),
                nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
            )
            layer_2_modules.append(layer_2_module_i)
        self.layer_2 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_2_modules)

        layer_3_modules = []
        for _ in range(num_modules):
            layer_3_module_i = nn.Sequential(
                Convolution3D(in_planes=128, out_planes=256),
                Convolution3D(in_planes=256, out_planes=256),
                nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
            )
            layer_3_modules.append(layer_3_module_i)
        self.layer_3 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_3_modules)

        layer_4_modules = []
        for _ in range(num_modules):
            layer_4_module_i = nn.Sequential(
                Convolution3D(in_planes=256, out_planes=512),
                Convolution3D(in_planes=512, out_planes=512),
                nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
            )
            layer_4_modules.append(layer_4_module_i)
        self.layer_4 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_4_modules)

        layer_5_modules = []
        for _ in range(num_modules):
            layer_5_module_i = nn.Sequential(
                Convolution3D(in_planes=512, out_planes=512),
                Convolution3D(in_planes=512, out_planes=512),
                nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
            )
            layer_5_modules.append(layer_5_module_i)
        self.layer_5 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_5_modules)

        # out_dim = 16384
        out_dim = 9216
        layer_output_modules = []
        for _, task_classes in task_outputs.items():
            layer_output_module_i = nn.Sequential(
                nn.Linear(in_features=out_dim, out_features=4096),
                nn.Linear(in_features=4096, out_features=task_classes),
                nn.Softmax(dim=1)
            )
            layer_output_modules.append(layer_output_module_i)
        self.layer_output = StaticTaskRouting(num_tasks=self.num_tasks, module_list=layer_output_modules)
    
    def forward(self, x):
        print(f'x shape input {x.shape}')
        x = self.layer_1(x)
        print(f'x shape layer 1 {x.shape}')
        x = self.layer_2(x)
        print(f'x shape layer 2 {x.shape}')
        x = self.layer_3(x)
        print(f'x shape layer 3 {x.shape}')
        x = self.layer_4(x)
        print(f'x shape layer 4 {x.shape}')
        x = self.layer_5(x)
        print(f'x shape layer 5 {x.shape}')
        x = x.flatten(1)
        x = self.layer_output(x)
        print(f'x shape layer ouput {x.shape}')
        return x