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
        return out
    
class CrossStitchPretrainedResNet400FL3(nn.Module):
    def __init__(
            self, 
            task_outputs,
            alpha_same, 
            alpha_diff, 
            model_depth,
            pretrained_model_path,
            num_freeze_layers=3,
            device='cpu',
            sample_size=112, 
            sample_duration=32
        ):
        super(CrossStitchPretrainedResNet400FL3, self).__init__()
        
        self.task_outputs = task_outputs
        self.num_tasks = len(list(task_outputs.keys()))

        self.num_freeze_layers = num_freeze_layers
        self.device = device
        
        self.inplanes = [128 for _ in range(self.num_tasks)]
        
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
   
   
        task_specific_models = []
        for task_id, task_classes in task_outputs.items():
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

        conv1_layers_per_tasks = []
        for task_id, _ in task_outputs.items():
            conv1_layers_per_tasks.append([str(task_id), task_specific_models[task_id].conv1])
        self.conv1 = nn.ModuleDict(conv1_layers_per_tasks)

        bn1_layers_per_tasks = []
        for task_id, _ in task_outputs.items():
            bn1_layers_per_tasks.append([str(task_id), task_specific_models[task_id].bn1])
        self.bn1 = nn.ModuleDict(bn1_layers_per_tasks)

        relu_layers_per_tasks = []
        for task_id, _ in task_outputs.items():
            relu_layers_per_tasks.append([str(task_id), task_specific_models[task_id].relu])
        self.relu = nn.ModuleDict(relu_layers_per_tasks)

        maxpool_layers_per_tasks = []
        for task_id, _ in task_outputs.items():
            maxpool_layers_per_tasks.append([str(task_id), task_specific_models[task_id].maxpool])
        self.maxpool = nn.ModuleDict(maxpool_layers_per_tasks)

        layer_1_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_1_per_tasks.append([str(task_id), task_specific_models[task_id].layer1])
        self.layer1 = nn.ModuleDict(layer_1_per_tasks)

        self.cross_stich_1 = CrossStitchUnit(self.num_tasks, 64, alpha_same, alpha_diff)

        layer_2_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_2_per_tasks.append([str(task_id), task_specific_models[task_id].layer2])
        self.layer2 = nn.ModuleDict(layer_2_per_tasks)
        
        self.cross_stich_2 = CrossStitchUnit(self.num_tasks, 128, alpha_same, alpha_diff)

        layer_3_per_tasks = []
        for task_id, _ in task_outputs.items():
            task_layer_3 = self._make_layer(task_id, BasicBlock, 256, layer_3, resnet_shortcut, stride=2)
            for m in task_layer_3.modules():
                if isinstance(m, nn.Conv3d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm3d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
            layer_3_per_tasks.append([str(task_id), task_layer_3])
        self.layer3 = nn.ModuleDict(layer_3_per_tasks)

        self.cross_stich_3 = CrossStitchUnit(self.num_tasks, 256, alpha_same, alpha_diff)

        layer_4_per_tasks = []
        for task_id, _ in task_outputs.items():
            task_layer_4 = self._make_layer(task_id, BasicBlock, 512, layer_4, resnet_shortcut, stride=2)
            for m in task_layer_4.modules():
                if isinstance(m, nn.Conv3d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm3d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
            layer_4_per_tasks.append([str(task_id), task_layer_4])
        self.layer4 = nn.ModuleDict(layer_4_per_tasks)

        self.cross_stich_4 = CrossStitchUnit(self.num_tasks, 512, alpha_same, alpha_diff)

        last_duration = int(math.ceil(sample_duration / 16))
        last_size = int(math.ceil(sample_size / 32))
        avgpool_per_tasks = []
        for task_id, _ in task_outputs.items():
            task_avgpool = nn.AvgPool3d((last_duration, last_size, last_size), stride=1)
            avgpool_per_tasks.append([str(task_id), task_avgpool])
        self.avgpool = nn.ModuleDict(avgpool_per_tasks)

        fc_layers_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_layers_per_tasks.append([str(task_id), task_specific_models[task_id].fc])        
        self.fc = nn.ModuleDict(fc_layers_per_tasks)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        
        #self.print_grad_status() 

    def _make_layer(self, task, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride != 1 or self.inplanes[task] != planes * block.expansion:
            if shortcut_type == 'A':
                downsample = partial(
                    downsample_basic_block,
                    planes=planes * block.expansion,
                    stride=stride,
                    device=self.device)
            else:
                downsample = nn.Sequential(
                    nn.Conv3d(
                        self.inplanes[task],
                        planes * block.expansion,
                        kernel_size=1,
                        stride=stride,
                        bias=False), nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(block(self.inplanes[task], planes, stride, downsample))
        self.inplanes[task] = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes[task], planes))

        return nn.Sequential(*layers)
    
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

    def forward(self, inputs):
        x, x_task = inputs
        task_to_video_in = {}
        for task_id in range(self.num_tasks):
            task_to_video_in[str(task_id)] = x
                
        tasks, xs = [], []
        for task, x in task_to_video_in.items():
            x = self.conv1[task](x)
            x = self.bn1[task](x)
            x = self.relu[task](x)
            x = self.maxpool[task](x)
            x = self.layer1[task](x)
            tasks.append(task)
            xs.append(x)
        task_to_video_1 = dict(zip(tasks, xs))
        
        task_to_video_1_cs = self.cross_stich_1(task_to_video_1)
        
        tasks, xs = [], []
        for task, x in task_to_video_1_cs.items():
            x = self.layer2[task](x)
            tasks.append(task)
            xs.append(x)
        task_to_video_2 = dict(zip(tasks, xs))
                
        task_to_video_2_cs = self.cross_stich_2(task_to_video_2)
        
        tasks, xs = [], []
        for task, x in task_to_video_2_cs.items():
            x = self.layer3[task](x)
            tasks.append(task)
            xs.append(x)
        task_to_video_3 = dict(zip(tasks, xs))
        
        task_to_video_3_cs = self.cross_stich_3(task_to_video_3)
        
        tasks, xs = [], []
        for task, x in task_to_video_3_cs.items():
            x = self.layer4[task](x)
            tasks.append(task)
            xs.append(x)
        task_to_video_4 = dict(zip(tasks, xs))
                
        task_to_video_4_cs = self.cross_stich_4(task_to_video_4)

        video_out = task_to_video_4_cs[str(x_task)]
        video_out = self.avgpool[str(x_task)](video_out)
        video_out = video_out.flatten(1)
        video_out = self.fc[str(x_task)](video_out)
        outputs = (video_out, x_task)
        return outputs