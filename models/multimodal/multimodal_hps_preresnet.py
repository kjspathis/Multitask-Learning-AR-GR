import math
import sys
import torch
from torch import nn
from typing import Callable, List, Sequence, Tuple, Union
from torchvision.models.video import r3d_18, R3D_18_Weights, r2plus1d_18, R2Plus1D_18_Weights

from models.baseline.basic_resnet import Convolution3D, BasicBlock, BasicStem, ResNet
from models.baseline.basic_convlstm import ConvLSTM


class HPSPretrainedResNetMultimodal(nn.Module):
    def __init__(
            self,
            num_classes: int,
            device: torch.device,
            dataset_pretrained_model_chooser: str,
            pretrained_model_path: str,
            num_freeze_layers: int = 3
        ) -> None:
        super().__init__()
        
        self.device = device
        self.num_freeze_layers = num_freeze_layers
        self.dataset_pretrained_model_chooser = dataset_pretrained_model_chooser

        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            print("Loading pretrained Kinetics model")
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
            print("Loading pretrained UCF101 model")
            self.model = ResNet(
                block=BasicBlock, 
                conv_makers=[Convolution3D] * 4, 
                layers=[2, 2, 2, 2], 
                stem=BasicStem, 
                num_classes=101
            )
            #self.model = generate_model(model_depth=18, num_classes=101)
            checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
        elif dataset_pretrained_model_chooser == "IsoGD":
            print("IsoGD pretrained model not available yet")
        else:
            print("Dataset not supported")
            sys.exit()
        
        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if self.num_freeze_layers > 0:
                self.freeze_layers()
                
        #_________________ fully connected layer _____________________#
        num_features = self.model.fc.in_features
        self.fc_rgb = nn.Linear(num_features, num_classes)
        self.fc_depth = nn.Linear(num_features, num_classes)
                
        #self.fc_fusion = nn.Linear(2*num_classes, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
            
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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        #########################################################################################################
        """_______________________________ batch = [rgb_videos, depth_videos] ________________________________"""
        #########################################################################################################
        rgb_video, depth_video = inputs
        
        rgb_video = self.model.stem(rgb_video)
        depth_video = self.model.stem(depth_video)
        
        rgb_video = self.model.layer1(rgb_video)
        depth_video = self.model.layer1(depth_video)
        
        rgb_video = self.model.layer2(rgb_video)
        depth_video = self.model.layer2(depth_video)
        
        rgb_video = self.model.layer3(rgb_video)
        depth_video = self.model.layer3(depth_video)
        
        rgb_video = self.model.layer4(rgb_video)
        depth_video = self.model.layer4(depth_video)
        
        rgb_video = self.model.avgpool(rgb_video)
        depth_video = self.model.avgpool(depth_video)
        
        rgb_video = rgb_video.flatten(1)
        depth_video = depth_video.flatten(1)
        
        rgb_video = self.fc_rgb(rgb_video)
        depth_video = self.fc_depth(depth_video)
        
        fusioned_data = torch.cat((rgb_video, depth_video), dim=1)
        outputs = self.fc_fusion(fusioned_data)
        
        return outputs

