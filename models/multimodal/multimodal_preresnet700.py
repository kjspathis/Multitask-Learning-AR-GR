import torch
import torch.nn as nn
import torchvision
import sys 
from typing import Any, Callable, List, Optional, Sequence, Tuple, Type, Union, Dict
from models.baseline.basic_resnet700 import generate_model

class PreTrainedResNetVideoMultimodal700(nn.Module):
    def __init__(
            self, 
            num_classes, 
            model_depth,
            device,
            dataset_pretrained_model_chooser,
            pretrained_model_path,
            num_freeze_layers=3,
            fusion_method="average"
        ):
        super(PreTrainedResNetVideoMultimodal700, self).__init__()
        
        self.num_classes = num_classes
        self.device = device
        self.num_freeze_layers = num_freeze_layers
        self.dataset_pretrained_model_chooser = dataset_pretrained_model_chooser
        self.pretrained_model_path = pretrained_model_path
        self.fusion_method = fusion_method

        ### RGB MODEL ###
        self.model_rgb = generate_model(model_depth=model_depth)
        checkpoint_rgb = torch.load(pretrained_model_path, map_location=self.device)
        state_dict_rgb = checkpoint_rgb["state_dict"]
        self.model_rgb.load_state_dict(state_dict_rgb)
        
        num_features_rgb = self.model_rgb.fc.in_features
        self.model_rgb.fc = nn.Linear(num_features_rgb, num_classes)

        ### DEPTH MODEL ###
        self.model_depth_nn = generate_model(model_depth=model_depth)
        checkpoint_depth_nn = torch.load(pretrained_model_path, map_location=self.device)
        state_dict_depth_nn = checkpoint_depth_nn["state_dict"]
        self.model.load_state_dict(state_dict_depth_nn)
        
        num_features_depth_nn = self.model_depth_nn.fc.in_features
        self.model_depth_nn.fc = nn.Linear(num_features_depth_nn, num_classes)


        if self.num_freeze_layers > 0:
            self.freeze_layers()

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def freeze_layers(self):
        ##############  RGB  ##############
        layers_to_freeze_rgb = [
            self.model_rgb.conv1,
            self.model_rgb.bn1,
            self.model_rgb.relu,
            self.model_rgb.maxpool,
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
            self.model_depth_nn.conv1,
            self.model_depth_nn.bn1,
            self.model_depth_nn.relu,
            self.model_depth_nn.maxpool,
            self.model_depth_nn.layer1,
            self.model_depth_nn.layer2,
            self.model_depth_nn.layer3,
            self.model_depth_nn.layer4
        ]
        for layer in layers_to_freeze_depth[:self.num_freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False

    def forward(self, inputs):
        rgb_video, depth_video = inputs

        ##############  RGB  ##############
        rgb_video = self.model_rgb.conv1(rgb_video)
        rgb_video = self.model_rgb.bn1(rgb_video)
        rgb_video = self.model_rgb.relu(rgb_video)
        
        # if not self.no_max_pool:
        #     rgb_video = self.model_rgb.maxpool(rgb_video)
        rgb_video = self.model_rgb.maxpool(rgb_video)

        rgb_video = self.model_rgb.layer1(rgb_video)
        rgb_video = self.model_rgb.layer2(rgb_video)
        rgb_video = self.model_rgb.layer3(rgb_video)
        rgb_video = self.model_rgb.layer4(rgb_video)
        rgb_video = self.model_rgb.avgpool(rgb_video)

        #rgb_video = rgb_video.flatten(1)
        rgb_video = rgb_video.view(rgb_video.size(0), -1)
        rgb_video = self.model_rgb.fc(rgb_video)

        ##############  Depth  ##############
        depth_video = self.model_depth_nn.conv1(depth_video)
        depth_video = self.model_depth_nn.bn1(depth_video)
        depth_video = self.model_depth_nn.relu(depth_video)
        
        # if not self.no_max_pool:
        #     depth_video = self.model_depth_nn.maxpool(depth_video)
        depth_video = self.model_depth_nn.maxpool(depth_video)

        depth_video = self.model_depth_nn.layer1(depth_video)
        depth_video = self.model_depth_nn.layer2(depth_video)
        depth_video = self.model_depth_nn.layer3(depth_video)
        depth_video = self.model_depth_nn.layer4(depth_video)
        depth_video = self.model_depth_nn.avgpool(depth_video)
        
        #depth_video = depth_video.flatten(1)
        depth_video = depth_video.view(depth_video.size(0), -1)
        depth_video = self.model_depth_nn.fc(depth_video)

        ### Average the outputs of RGB and Depth ###
        if self.fusion_method == "average":
            outputs = (rgb_video + depth_video) / 2.0
                    
        ### Maximum the outputs of RGB and Depth ###
        #outputs = torch.max(rgb_video, depth_video)
        
        return outputs
