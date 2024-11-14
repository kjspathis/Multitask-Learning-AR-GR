import torch
import torch.nn as nn
import sys 

#from models.baseline.basic_resnet700 import get_inplanes, BasicBlock700, Bottleneck700, ResNet700
#from models.baseline.basic_resnet700 import generate_model

from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_inplanes():
    return [64, 128, 256, 512]


def conv3x3x3(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=3,
                     stride=stride,
                     padding=1,
                     bias=False)


def conv1x1x1(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=1,
                     stride=stride,
                     bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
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


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv1x1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = conv3x3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self,
                 block,
                 layers,
                 block_inplanes,
                 device,
                 n_input_channels=3,
                 conv1_t_size=7,
                 conv1_t_stride=1,
                 no_max_pool=False,
                 shortcut_type='B',
                 widen_factor=1.0,
                 n_classes=400):
        super().__init__()

        block_inplanes = [int(x * widen_factor) for x in block_inplanes]

        self.in_planes = 64 #block_inplanes[0]
        self.no_max_pool = no_max_pool

        self.conv1 = nn.Conv3d(n_input_channels,
                               self.in_planes,
                               kernel_size=(conv1_t_size, 7, 7),
                               stride=(conv1_t_stride, 2, 2),
                               padding=(conv1_t_size // 2, 3, 3),
                               bias=False)
        self.bn1 = nn.BatchNorm3d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, block_inplanes[0], layers[0],
                                       shortcut_type)
        self.layer2 = self._make_layer(block,
                                       block_inplanes[1],
                                       layers[1],
                                       shortcut_type,
                                       stride=2)
        self.layer3 = self._make_layer(block,
                                       block_inplanes[2],
                                       layers[2],
                                       shortcut_type,
                                       stride=2)
        self.layer4 = self._make_layer(block,
                                       block_inplanes[3],
                                       layers[3],
                                       shortcut_type,
                                       stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(block_inplanes[3] * block.expansion, n_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight,
                                        mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            # elif isinstance(m, nn.Linear):
            #     nn.init.normal_(m.weight, 0, 0.01)
            #     nn.init.constant_(m.bias, 0)

    def _downsample_basic_block(self, x, planes, stride):
        out = F.avg_pool3d(x, kernel_size=1, stride=stride)
        zero_pads = torch.zeros(out.size(0), planes - out.size(1), out.size(2),
                                out.size(3), out.size(4))
        if isinstance(out.data, torch.cuda.FloatTensor):
            zero_pads = zero_pads.cuda()

        zero_pads = zero_pads.to(out.device)
        out = torch.cat([out.data, zero_pads], dim=1)

        return out

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            if shortcut_type == 'A':
                downsample = partial(self._downsample_basic_block,
                                     planes=planes * block.expansion,
                                     stride=stride)
            else:
                downsample = nn.Sequential(
                    conv1x1x1(self.in_planes, planes * block.expansion, stride),
                    nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(
            block(
                in_planes=self.in_planes,
                planes=planes,
                stride=stride,
                downsample=downsample
            )
        )
        self.in_planes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        if not self.no_max_pool:
            x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)

        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x


def generate_model(model_depth, **kwargs):
    assert model_depth in [10, 18, 34, 50, 101, 152, 200]

    if model_depth == 10:
        model = ResNet(BasicBlock, [1, 1, 1, 1], get_inplanes(), **kwargs)
    elif model_depth == 18:
        model = ResNet(BasicBlock, [2, 2, 2, 2], get_inplanes(), **kwargs)
    elif model_depth == 34:
        model = ResNet(BasicBlock, [3, 4, 6, 3], get_inplanes(), **kwargs)
    elif model_depth == 50:
        model = ResNet(Bottleneck, [3, 4, 6, 3], get_inplanes(), **kwargs)
    elif model_depth == 101:
        model = ResNet(Bottleneck, [3, 4, 23, 3], get_inplanes(), **kwargs)
    elif model_depth == 152:
        model = ResNet(Bottleneck, [3, 8, 36, 3], get_inplanes(), **kwargs)
    elif model_depth == 200:
        model = ResNet(Bottleneck, [3, 24, 36, 3], get_inplanes(), **kwargs)

    return model

class PreTrainedResNetVideo700(nn.Module):
    def __init__(
            self, 
            num_classes, 
            model_depth,
            pretrained_model_path,
            num_freeze_layers=3,
            device='cpu'
        ):
        super(PreTrainedResNetVideo700, self).__init__()
        
        self.num_classes = num_classes
        self.num_freeze_layers = num_freeze_layers
        self.device = device
        
        #pretrained_model_path = "/gpu-data/pretrained_models/r3d18_K_200ep.pth"
        #pretrained_model_path = pretrained_model_path

        # self.model = generate_model(model_depth=50)
        # pretrained_model_path = "/gpu-data/pretrained_models/r3d50_K_200ep.pth"
        
        
        # self.model = generate_model(
        #     model_depth=model_depth,
        #     num_classes=num_classes,
        # )

        resnet_shortcut = 'A'
        if model_depth == 18 or model_depth == 34 :
            resnet_shortcut = 'A'
        else:
            resnet_shortcut = 'B'
        # default values for options 
        # kinetics_n_classes = 400
        # kinetics_conv1_t_size = 7
        # kinetics_conv1_t_stride = 1 
        # kinetics_no_max_pool = 'store_true'
        # kinetics_resnet_widen_factor = 1.0
        
        model_layers = generate_model(
            model_depth=model_depth,
            shortcut_type=resnet_shortcut,
            device=self.device
        )
        
        #self.model = generate_model(model_depth=model_depth)
        #print(self.model)
        
        checkpoint = torch.load(pretrained_model_path, map_location=self.device)
        #checkpoint = torch.load(pretrained_model_path, map_location='cpu')
        state_dict = checkpoint["state_dict"]

        # Remove 'module.' prefix if it exists
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace("module.", "")  # Remove the 'module.' prefix
            new_state_dict[new_key] = value
            
        #print(list(new_state_dict.keys()))
        print(100*'=')
        #print(state_dict)
        #sys.exit()
        model_layers.load_state_dict(new_state_dict)
        
        num_features = model_layers.fc.in_features
        model_layers.fc = nn.Linear(num_features, num_classes)

        self.stem = nn.Sequential(
            model_layers.conv1,
            model_layers.bn1,
            model_layers.relu,
            model_layers.maxpool
        )        
        
        # self.conv1 = nn.Conv3d(in_channels=3, out_channels=64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        # self.conv1 = nn.Conv3d(in_channels=3, out_channels=64, kernel_size=(7, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        # self.bn1 = nn.BatchNorm3d(num_features=64)
        # self.relu = nn.ReLU(inplace=True)
        
        self.layer1 = model_layers.layer1
        self.layer2 = model_layers.layer2
        self.layer3 = model_layers.layer3
        self.layer4 = model_layers.layer4
        self.avgpool = model_layers.avgpool
        self.fc = model_layers.fc

        # self.model.to(self.device)
        # # keys = []
        # # for name, value in self.model.named_parameters():
        # #     keys.append(name)
        # # print(keys)
        # # print(100*'=')
        # print(self.model)
        # print(100*'=')
        # print(self.model.conv1)
        # print(100*'=')
        # print(self.model.maxpool)
        # print(100*'=')
        # print(self.model.layer1)
        # sys.exit()
        if self.num_freeze_layers > 0:
            self.freeze_layers()

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        
        # print(100*'=')
        # print(self.model)

    def freeze_layers(self):
        ### previous approach 072324
        # layers_to_freeze = ['conv1', 'bn1', 'relu', 'maxpool', 'layer1', 'layer2', 'layer3', 'layer4']
        # for name, param in self.model.named_parameters():
        #     if any(layer_name in name for layer_name in layers_to_freeze):
        #         param.requires_grad = False

        ### new approach 072324
        # layers_to_freeze = [
        #     self.model.conv1,
        #     self.model.bn1,
        #     self.model.relu,
        #     self.model.maxpool,
        #     self.model.layer1,
        #     self.model.layer2,
        #     self.model.layer3,
        #     self.model.layer4
        # ]
        # for layer in layers_to_freeze[:self.num_freeze_layers]:
        #     for param in layer.parameters():
        #         param.requires_grad = False
        
        ### new approach 110824
        # layers_to_freeze = [
        #     'conv1.', 'bn1.', 'relu.', 'maxpool.','layer1.', 'layer2.', 'layer3.', 'layer4.'
        # ]
        # for layer_name in layers_to_freeze[:self.num_freeze_layers]:
        #     for name, value in self.model.named_parameters():
        #         if layer_name in name:
        #             value.requires_grad = False

        layers_to_freeze = [
            self.stem,
            # self.model.conv1,
            # self.model.bn1,
            # self.model.relu,
            self.layer1,
            self.layer2,
            self.layer3,
            self.layer4
        ]
        for layer in layers_to_freeze[:self.num_freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False

    def forward(self, x):
        # x = self.model.conv1(x)
        # x = self.model.bn1(x)
        # x = self.model.relu(x)
        # x = self.model.maxpool(x)
        # x = self.model.layer1(x)
        # x = self.model.layer2(x)
        # x = self.model.layer3(x)
        # x = self.model.layer4(x)
        # x = self.model.avgpool(x)
        
        # #x = x.view(x.size(0), -1)
        # x = x.flatten(1)
        # x = self.model.fc(x)
        x = self.stem(x)
        
        # x = self.conv1(x)
        # x = self.bn1(x)
        # x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x

# if __name__ == "__main__":
#     model = PreTrainedResNetVideo700(num_classes=700, model_depth=18, pretrained_model_path="/gpu-data/pretrained_models/r3d18_K_200ep.pth", num_freeze_layers=8, device="cpu")
#     print(model)
#     x = torch.randn(1, 3, 16, 112, 112)
#     y = model(x)
#     print(y.size())