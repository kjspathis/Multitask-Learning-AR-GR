import copy 
import torch
import torch.nn as nn
import sys
from torchvision.models.video import r3d_18, R3D_18_Weights, r2plus1d_18, R2Plus1D_18_Weights

from dataloaders.multitask.task_routing import IgnoreTaskRouting, StaticTaskRouting, LearnedTaskRouting
from models.baseline.basic_resnet import Convolution3D, BasicBlock, Bottleneck, BasicStem, ResNet


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)
    
# class PreTrainedR3D18LWS(nn.Module):
#     def __init__(
#             self, 
#             task_outputs, 
#             num_modules, 
#             device,
#             dataset_pretrained_model_chooser,
#             pretrained_model_path,
#             num_freeze_layers=3
#         ):
#         super(PreTrainedR3D18LWS, self).__init__()
        
#         self.device = device
#         self.in_planes = 64
#         self.num_tasks = len(list(task_outputs.keys()))
#         self.num_modules = num_modules
#         self.num_freeze_layers = num_freeze_layers

#         if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
#             if "r3d18" in dataset_pretrained_model_chooser:
#                 model = r3d_18(weights=R3D_18_Weights.DEFAULT)
#                 models = []
#                 for _ in range(self.num_tasks):
#                     weights = R3D_18_Weights.DEFAULT
#                     models.append(r3d_18(weights=weights))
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
#             checkpoint = torch.load(pretrained_model_path, map_location=self.device)
#             self.model.load_state_dict(checkpoint)
#         elif "IsoGD" in dataset_pretrained_model_chooser:
#             print("IsoGD pretrained model not available yet")
#         else:
#             print("Dataset not supported")
#             sys.exit()
        
#         if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
#             if self.num_freeze_layers > 0:
#                 layers_to_freeze = [
#                     model.stem,
#                     model.layer1,
#                     model.layer2,
#                     model.layer3,
#                     model.layer4
#                 ]
#                 for layer in layers_to_freeze[:self.num_freeze_layers]:
#                     for param in layer.parameters():
#                         param.requires_grad = False

#                 for task_id in range(self.num_tasks):
#                     layers_to_freeze_per_task = [
#                         models[task_id].stem,
#                         models[task_id].layer1,
#                         models[task_id].layer2,
#                         models[task_id].layer3,
#                         models[task_id].layer4
#                     ]
#                     for layer in layers_to_freeze_per_task[:self.num_freeze_layers]:
#                         for param in layer.parameters():
#                             param.requires_grad = False

#         self.stem = IgnoreTaskRouting(wrapped=model.stem)
        
#         layer_1_per_tasks = [models[task_id].layer1 for task_id in range(self.num_tasks)]
#         self.layer1 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_1_per_tasks)

#         layer_2_per_tasks = [models[task_id].layer2 for task_id in range(self.num_tasks)]
#         self.layer2 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_2_per_tasks)

#         layer_3_per_tasks = [models[task_id].layer3 for task_id in range(self.num_tasks)]
#         self.layer3 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_3_per_tasks)

#         layer_4_per_tasks = [models[task_id].layer4 for task_id in range(self.num_tasks)]
#         self.layer4 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_4_per_tasks)

#         self.avgpool = IgnoreTaskRouting(wrapped=model.avgpool)
#         self.flatten = IgnoreTaskRouting(wrapped=Flatten())
        
#         num_features = model.fc.in_features
#         self.fc = StaticTaskRouting(self.num_tasks, [nn.Linear(num_features, task_classes) for _, task_classes in task_outputs.items()])

#     def forward(self, x):
#         x = self.stem(x)
#         x = self.layer1(x)
#         x = self.layer2(x)
#         x = self.layer3(x)
#         x = self.layer4(x)
#         x = self.avgpool(x)
#         x = self.flatten(x)
#         x = self.fc(x)
#         x = (x[0].squeeze(1), x[1])     
#         return x

#######################################################################################################################################
#######################################################################################################################################
#######################################################################################################################################
    
class PreTrainedR3D18LWS(nn.Module):
    def __init__(
            self, 
            task_outputs, 
            num_modules, 
            device,
            dataset_pretrained_model_chooser,
            pretrained_model_path,
            num_freeze_layers=3
        ):
        super(PreTrainedR3D18LWS, self).__init__()
        
        self.device = device
        self.in_planes = 64
        self.num_tasks = len(list(task_outputs.keys()))
        self.num_modules = num_modules
        self.num_freeze_layers = num_freeze_layers

        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if "r3d18" in dataset_pretrained_model_chooser:
                weights = R3D_18_Weights.DEFAULT
                self.model = r3d_18(weights=weights)
            elif "r2plus1d18" in dataset_pretrained_model_chooser:
                weights = R2Plus1D_18_Weights.DEFAULT
                self.model = r2plus1d_18(weights=weights)
            else:
                print("Wrong input for dataset_pretrained_model_chooser")
                sys.exit()
        elif "pretrained_UCF101" in dataset_pretrained_model_chooser:
            self.model = ResNet(
                block=BasicBlock, 
                conv_makers=[Convolution3D] * 4, 
                layers=[2, 2, 2, 2], 
                stem=BasicStem, 
                num_classes=101
            )
            checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
        elif "IsoGD" in dataset_pretrained_model_chooser:
            print("IsoGD pretrained model not available yet")
        else:
            print("Dataset not supported")
            sys.exit()
        
        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if self.num_freeze_layers > 0:
                self.freeze_layers()

        self.stem = IgnoreTaskRouting(wrapped=self.model.stem)
        
        layer_1_per_tasks = [copy.deepcopy(self.model.layer1) for _ in range(self.num_tasks)]
        self.layer1 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_1_per_tasks)

        layer_2_per_tasks = [copy.deepcopy(self.model.layer2) for _ in range(self.num_tasks)]
        self.layer2 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_2_per_tasks)

        layer_3_per_tasks = [copy.deepcopy(self.model.layer3) for _ in range(self.num_tasks)]
        self.layer3 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_3_per_tasks)

        layer_4_per_tasks = [copy.deepcopy(self.model.layer4) for _ in range(self.num_tasks)]
        self.layer4 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_4_per_tasks)

        self.avgpool = IgnoreTaskRouting(wrapped=self.model.avgpool)
        self.flatten = IgnoreTaskRouting(wrapped=Flatten())
        
        num_features = self.model.fc.in_features
        self.fc = StaticTaskRouting(self.num_tasks, [nn.Linear(num_features, task_classes) for _, task_classes in task_outputs.items()])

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

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)
        x = (x[0].squeeze(1), x[1])     
        return x
