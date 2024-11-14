import torch
import torch.nn as nn
import torchvision
from torchvision.models.video import r3d_18, R3D_18_Weights, r2plus1d_18, R2Plus1D_18_Weights
import sys 
from typing import Any, Callable, List, Optional, Sequence, Tuple, Type, Union, Dict


###########################################################################################################################
###...................................... PretrainedResNetVideo all in one .............................................###
###########################################################################################################################

class PreTrainedResNetVideoMultimodal(nn.Module):
    def __init__(
            self, 
            num_classes, 
            device,
            dataset_pretrained_model_chooser,
            pretrained_model_path,
            num_freeze_layers=3,
            # num_freeze_layers=7,
            fusion_method="average"
        ):
        super(PreTrainedResNetVideoMultimodal, self).__init__()
        
        self.num_classes = num_classes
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
                self.model_rgb.fc = nn.Linear(num_features, num_classes)

                ##############  Depth  ##############
                self.model_depth = r3d_18(weights=weights)
                num_features = self.model_depth.fc.in_features
                self.model_depth.fc = nn.Linear(num_features, num_classes)       
        
        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if self.num_freeze_layers > 0:
                self.freeze_layers()
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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

    def forward(self, inputs):
        #########################################################################################################
        """_______________________________ batch = [rgb_videos, depth_videos] ________________________________"""
        #########################################################################################################
        rgb_video, depth_video = inputs

        ##############  RGB  ##############
        rgb_video = self.model_rgb.stem(rgb_video)
        rgb_video = self.model_rgb.layer1(rgb_video)
        rgb_video = self.model_rgb.layer2(rgb_video)
        rgb_video = self.model_rgb.layer3(rgb_video)
        rgb_video = self.model_rgb.layer4(rgb_video)
        rgb_video = self.model_rgb.avgpool(rgb_video)
        rgb_video = rgb_video.flatten(1)
        rgb_video = self.model_rgb.fc(rgb_video)

        ##############  Depth  ##############
        depth_video = self.model_depth.stem(depth_video)
        depth_video = self.model_depth.layer1(depth_video)
        depth_video = self.model_depth.layer2(depth_video)
        depth_video = self.model_depth.layer3(depth_video)
        depth_video = self.model_depth.layer4(depth_video)
        depth_video = self.model_depth.avgpool(depth_video)
        depth_video = depth_video.flatten(1)
        depth_video = self.model_depth.fc(depth_video)

        ### Average the outputs of RGB and Depth ###
        if self.fusion_method == "average":
            outputs = (rgb_video + depth_video) / 2.0
                    
        ### Maximum the outputs of RGB and Depth ###
        #outputs = torch.max(rgb_video, depth_video)
        
        return outputs

