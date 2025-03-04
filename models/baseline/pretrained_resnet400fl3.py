import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import math
from functools import partial
from collections import OrderedDict 
import sys

from models.baseline.basic_resnet400 import generate_resnets400, downsample_basic_block, BasicBlock


class PreTrainedResNetVideo400FL3(nn.Module):
    def __init__(
            self, 
            num_classes, 
            model_depth,
            pretrained_model_path,
            num_freeze_layers=3,
            device='cpu',
            sample_size=112, 
            sample_duration=32
        ):
        super(PreTrainedResNetVideo400FL3, self).__init__()
        
        self.num_classes = num_classes
        self.num_freeze_layers = num_freeze_layers
        self.device = device
        
        self.inplanes = 128
        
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
   
        self.model = generate_resnets400(
            model_depth=model_depth,
            shortcut_type=resnet_shortcut,
            device=self.device
        )   

        checkpoint = torch.load(pretrained_model_path, map_location=self.device)
        state_dict = checkpoint["state_dict"]

        # Remove 'module.' prefix if it exists
        new_state_dict = OrderedDict()
        for key, value in state_dict.items():
            new_key = key.replace("module.", "")  # Remove the 'module.' prefix
            # new_key = '.'.join(key.split('.')[1:])
            new_state_dict[new_key] = value
        
        #compare_model_keys(model=self.model, state_dict=new_state_dict)

        self.model.load_state_dict(new_state_dict)
        
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)

        if self.num_freeze_layers > 0:
            self.freeze_layers()

        self.model.layer3 = self._make_layer(BasicBlock, 256, layer_3, resnet_shortcut, stride=2)
        self.model.layer4 = self._make_layer(BasicBlock, 512, layer_4, resnet_shortcut, stride=2)
        
        last_duration = int(math.ceil(sample_duration / 16))
        last_size = int(math.ceil(sample_size / 32))
        
        self.model.avgpool = nn.AvgPool3d((last_duration, last_size, last_size), stride=1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        
        for layer in [self.model.layer3, self.model.layer4]:
            for m in layer.modules():
                if isinstance(m, nn.Conv3d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm3d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

        self.print_grad_status() 

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            if shortcut_type == 'A':
                downsample = partial(
                    downsample_basic_block,
                    planes=planes * block.expansion,
                    stride=stride,
                    device=self.device)
            else:
                downsample = nn.Sequential(
                    nn.Conv3d(
                        self.inplanes,
                        planes * block.expansion,
                        kernel_size=1,
                        stride=stride,
                        bias=False), nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)
    
    def freeze_layers(self):
        # Freeze all layers before the ft_begin_index
        for name, param in self.model.named_parameters():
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

    def forward(self, x):
        # x = self.model(x)
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)

        x = self.model.avgpool(x)

        x = x.view(x.size(0), -1)
        x = self.model.fc(x)
        return x

def compare_model_keys(model, state_dict):
    """
    Compare the keys of a PyTorch model's state_dict with a loaded state_dict.

    Args:
        model (torch.nn.Module): The PyTorch model.
        state_dict (OrderedDict): The state dictionary to compare with the model's.

    Returns:
        None: Prints the discrepancies.
    """
    model_keys = set(model.state_dict().keys())
    loaded_keys = set(state_dict.keys())

    # Keys present in the model but missing in the loaded state_dict
    #missing_in_loaded = model_keys - loaded_keys
    missing_in_loaded = sorted(model_keys - loaded_keys)

    # Keys present in the loaded state_dict but missing in the model
    #extra_in_loaded = loaded_keys - model_keys
    extra_in_loaded = sorted(loaded_keys - model_keys)

    if missing_in_loaded:
        print("\nKeys in the model but missing in the loaded state_dict:")
        for key in missing_in_loaded:
            print(f"  - {key}")
    else:
        print("\nNo keys are missing in the loaded state_dict.")

    if extra_in_loaded:
        print("\nKeys in the loaded state_dict but missing in the model:")
        for key in extra_in_loaded:
            print(f"  - {key}")
    else:
        print("\nNo extra keys in the loaded state_dict.")

    # Check for mismatched tensor shapes
    mismatched_shapes = []
    for key in model_keys & loaded_keys:
        model_shape = model.state_dict()[key].shape
        loaded_shape = state_dict[key].shape
        if model_shape != loaded_shape:
            mismatched_shapes.append((key, model_shape, loaded_shape))

    if mismatched_shapes:
        print("\nKeys with mismatched shapes:")
        for key, model_shape, loaded_shape in mismatched_shapes:
            print(f"  - {key}: model shape {model_shape}, loaded shape {loaded_shape}")
    else:
        print("\nNo keys with mismatched shapes.")


if __name__ == "__main__":
    is_cuda = torch.cuda.is_available()
    if is_cuda:
        device = torch.device("cuda:0")
        print("GPU is available")
    else:
        device = torch.device("cpu")
        print("GPU not available, CPU used")
    #model = PreTrainedResNetVideo700(num_classes=700, model_depth=18, pretrained_model_path="/gpu-data/pretrained_models/r3d18_K_200ep.pth", num_freeze_layers=3, device=device)
    model = PreTrainedResNetVideo400FL3(num_classes=101, model_depth=18, pretrained_model_path="/gpu-data/pretrained_models/resnet-18-kinetics.pth", num_freeze_layers=3, device=device)
    #print(model)
    x = torch.randn(1, 3, 32, 112, 112)
    y = model(x)
    print(y.size())