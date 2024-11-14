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
    
class PreTrainedR3D18LWS_Multimodal(nn.Module):
    def __init__(
            self, 
            task_outputs, 
            num_modules, 
            device,
            dataset_pretrained_model_chooser,
            pretrained_model_path,
            num_freeze_layers=3, 
            fusion_method: str = "average"
        ):
        super(PreTrainedR3D18LWS_Multimodal, self).__init__()
        
        self.device = device
        self.in_planes = 64
        self.num_tasks = len(list(task_outputs.keys()))
        self.num_modules = num_modules
        self.num_freeze_layers = num_freeze_layers
        self.nes_or_sgd = "sgd"
        self.fusion_method = fusion_method

        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if "r3d18" in dataset_pretrained_model_chooser:
                # model = r3d_18(weights=R3D_18_Weights.DEFAULT)
                models = []
                for _ in range(self.num_tasks):
                    weights = R3D_18_Weights.DEFAULT
                    models.append(r3d_18(weights=weights))
        
        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if self.num_freeze_layers > 0:
                # layers_to_freeze = [
                #     model.stem,
                #     model.layer1,
                #     model.layer2,
                #     model.layer3,
                #     model.layer4
                # ]
                # for layer in layers_to_freeze[:self.num_freeze_layers]:
                #     for param in layer.parameters():
                #         param.requires_grad = False

                for task_id in range(self.num_tasks):
                    layers_to_freeze_per_task = [
                        models[task_id].stem,
                        models[task_id].layer1,
                        models[task_id].layer2,
                        models[task_id].layer3,
                        models[task_id].layer4
                    ]
                    for layer in layers_to_freeze_per_task[:self.num_freeze_layers]:
                        for param in layer.parameters():
                            param.requires_grad = False

        #self.stem = IgnoreTaskRouting(wrapped=model.stem)
        self.stem = IgnoreTaskRouting(wrapped=models[0].stem)

        layer_1_per_tasks = [models[task_id].layer1 for task_id in range(self.num_tasks)]
        self.layer1 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_1_per_tasks)

        layer_2_per_tasks = [models[task_id].layer2 for task_id in range(self.num_tasks)]
        self.layer2 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_2_per_tasks)

        layer_3_per_tasks = [models[task_id].layer3 for task_id in range(self.num_tasks)]
        self.layer3 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_3_per_tasks)

        layer_4_per_tasks = [models[task_id].layer4 for task_id in range(self.num_tasks)]
        self.layer4 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_4_per_tasks)

        #self.avgpool = IgnoreTaskRouting(wrapped=model.avgpool)
        self.avgpool = IgnoreTaskRouting(wrapped=models[0].avgpool)
        self.flatten = IgnoreTaskRouting(wrapped=Flatten())
        
        num_features = models[0].fc.in_features
        self.fc = StaticTaskRouting(self.num_tasks, [nn.Linear(num_features, task_classes) for _, task_classes in task_outputs.items()])
    
    def change_nes_or_sgd(self, set_nes_or_sgd: str):
        # if self.nes_or_sgd == "nes":
        #     self.nes_or_sgd = "sgd"
        # elif self.nes_or_sgd == "sgd":
        #     self.nes_or_sgd = "nes"
        # else:
        #     print("Wrong optimizer! Options: nes, sgd")
        #     sys.exit()
        self.nes_or_sgd = set_nes_or_sgd
        return None

    def forward(self, x):
        if self.training:
            # batch = [videos, tasks]
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.avgpool(x)
            x = self.flatten(x)
            x = self.fc(x)
            x = (x[0].squeeze(1), x[1])  
        else:
            if self.nes_or_sgd == "nes":
                # batch = [videos, tasks]
                x = self.stem(x)
                x = self.layer1(x)
                x = self.layer2(x)
                x = self.layer3(x)
                x = self.layer4(x)
                x = self.avgpool(x)
                x = self.flatten(x)
                x = self.fc(x)
                x = (x[0].squeeze(1), x[1]) 
            else: 
                # batch = [rgb_videos, depth_videos]
                rgb_video, depth_video = x

                ##############  RGB  ##############
                rgb_video = (rgb_video, 0)
                rgb_video = self.stem(rgb_video)
                rgb_video = self.layer1(rgb_video)
                rgb_video = self.layer2(rgb_video)
                rgb_video = self.layer3(rgb_video)
                rgb_video = self.layer4(rgb_video)
                rgb_video = self.avgpool(rgb_video)
                rgb_video = self.flatten(rgb_video)
                rgb_video = self.fc(rgb_video)
                rgb_video = rgb_video[0].squeeze(1)

                ##############  Depth  ##############
                depth_video = (depth_video, 1)
                depth_video = self.stem(depth_video)
                depth_video = self.layer1(depth_video)
                depth_video = self.layer2(depth_video)
                depth_video = self.layer3(depth_video)
                depth_video = self.layer4(depth_video)
                depth_video = self.avgpool(depth_video)
                depth_video = self.flatten(depth_video)
                depth_video = self.fc(depth_video)
                depth_video = depth_video[0].squeeze(1)

                ### Average the outputs of RGB and Depth ###
                if self.fusion_method == "average":
                    x = (rgb_video + depth_video) / 2.0
                
                ### Maximum the outputs of RGB and Depth ###
                #x = torch.max(rgb_video, depth_video)
        return x
