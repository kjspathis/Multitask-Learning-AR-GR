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


class BasicBlock700(nn.Module):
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


class Bottleneck700(nn.Module):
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


class ResNet700Multimodal(nn.Module):
    def __init__(
            self,
            block,
            layers,
            block_inplanes,
            n_input_channels=3,
            conv1_t_size=7,
            conv1_t_stride=1,
            no_max_pool=False,
            shortcut_type='B',
            widen_factor=1.0,
            num_classes=700,
            fusion_method="average"
        ):
        super().__init__()

        block_inplanes = [int(x * widen_factor) for x in block_inplanes]

        self.in_planes = 64 #block_inplanes[0]
        self.no_max_pool = no_max_pool
        self.fusion_method = fusion_method

        ### RGB LAYERS
        self.conv1_rgb = nn.Conv3d(n_input_channels,
                               self.in_planes,
                               kernel_size=(conv1_t_size, 7, 7),
                               stride=(conv1_t_stride, 2, 2),
                               padding=(conv1_t_size // 2, 3, 3),
                               bias=False)
        self.bn1_rgb = nn.BatchNorm3d(self.in_planes)
        self.relu_rgb = nn.ReLU(inplace=True)
        self.maxpool_rgb = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1_rgb = self._make_layer(block, block_inplanes[0], layers[0],
                                       shortcut_type)
        self.layer2_rgb = self._make_layer(block,
                                       block_inplanes[1],
                                       layers[1],
                                       shortcut_type,
                                       stride=2)
        self.layer3_rgb = self._make_layer(block,
                                       block_inplanes[2],
                                       layers[2],
                                       shortcut_type,
                                       stride=2)
        self.layer4_rgb = self._make_layer(block,
                                       block_inplanes[3],
                                       layers[3],
                                       shortcut_type,
                                       stride=2)

        self.avgpool_rgb = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc_rgb = nn.Linear(block_inplanes[3] * block.expansion, num_classes)

        ### DEPTH LAYERS
        self.conv1_depth = nn.Conv3d(n_input_channels,
                               self.in_planes,
                               kernel_size=(conv1_t_size, 7, 7),
                               stride=(conv1_t_stride, 2, 2),
                               padding=(conv1_t_size // 2, 3, 3),
                               bias=False)
        self.bn1_depth = nn.BatchNorm3d(self.in_planes)
        self.relu_depth = nn.ReLU(inplace=True)
        self.maxpool_depth = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1_depth = self._make_layer(block, block_inplanes[0], layers[0],
                                       shortcut_type)
        self.layer2_depth = self._make_layer(block,
                                       block_inplanes[1],
                                       layers[1],
                                       shortcut_type,
                                       stride=2)
        self.layer3_depth = self._make_layer(block,
                                       block_inplanes[2],
                                       layers[2],
                                       shortcut_type,
                                       stride=2)
        self.layer4_depth = self._make_layer(block,
                                       block_inplanes[3],
                                       layers[3],
                                       shortcut_type,
                                       stride=2)

        self.avgpool_depth = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc_depth = nn.Linear(block_inplanes[3] * block.expansion, num_classes)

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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        rgb_video, depth_video = inputs
        ### RGB LAYERS
        rgb_video = self.conv1_rgb(rgb_video)
        rgb_video = self.bn1_rgb(rgb_video)
        rgb_video = self.relu_rgb(rgb_video)
        if not self.no_max_pool:
            rgb_video = self.maxpool_rgb(rgb_video)

        rgb_video = self.layer1_rgb(rgb_video)
        rgb_video = self.layer2_rgb(rgb_video)
        rgb_video = self.layer3_rgb(rgb_video)
        rgb_video = self.layer4_rgb(rgb_video)

        rgb_video = self.avgpool_rgb(rgb_video)

        rgb_video = rgb_video.view(rgb_video.size(0), -1)
        rgb_video = self.fc_rgb(rgb_video)

        ### DEOTH LAYERS
        depth = self.conv1_depth(depth)
        depth = self.bn1_depth(depth)
        depth = self.relu_depth(depth)
        if not self.no_max_pool:
            depth = self.maxpool_depth(depth)

        depth = self.layer1_depth(depth)
        depth = self.layer2_depth(depth)
        depth = self.layer3_depth(depth)
        depth = self.layer4_depth(depth)

        depth = self.avgpool_depth(depth)

        depth = depth.view(depth.size(0), -1)
        depth = self.fc_depth(depth)

        ### Average the outputs of RGB and Depth ###
        if self.fusion_method == "average":
            outputs = (rgb_video + depth_video) / 2.0

        return outputs


def generate_model_multimodal(model_depth, **kwargs):
    assert model_depth in [10, 18, 34, 50, 101, 152, 200]

    if model_depth == 10:
        model = ResNet700Multimodal(BasicBlock700, [1, 1, 1, 1], get_inplanes(), **kwargs)
    elif model_depth == 18:
        model = ResNet700Multimodal(BasicBlock700, [2, 2, 2, 2], get_inplanes(), **kwargs)
    elif model_depth == 34:
        model = ResNet700Multimodal(BasicBlock700, [3, 4, 6, 3], get_inplanes(), **kwargs)
    elif model_depth == 50:
        model = ResNet700Multimodal(Bottleneck700, [3, 4, 6, 3], get_inplanes(), **kwargs)
    elif model_depth == 101:
        model = ResNet700Multimodal(Bottleneck700, [3, 4, 23, 3], get_inplanes(), **kwargs)
    elif model_depth == 152:
        model = ResNet700Multimodal(Bottleneck700, [3, 8, 36, 3], get_inplanes(), **kwargs)
    elif model_depth == 200:
        model = ResNet700Multimodal(Bottleneck700, [3, 24, 36, 3], get_inplanes(), **kwargs)
    return model