###################################################################################################################################
###__________________________________ ResNet Customized Pytorch Implementation _______________________________________### start ###
###################################################################################################################################

import torch
import torch.nn as nn
from typing import Any, Callable, List, Optional, Sequence, Tuple, Type, Union, Dict


class Convolution3D(nn.Conv3d):
    def __init__(
            self, 
            in_planes: int, 
            mid_planes: int, 
            out_planes: int, 
            kernel_size : Union[int,Tuple] = (3, 3, 3), 
            stride: Union[int,Tuple] = 1,
            padding: Union[int,Tuple] = 1, 
            bias: bool = False
        ):
        """ Create a 3D Convolutional Layer 

        Args:
            in_planes (int): number of channels in the input image.
            mid_planes (int): number of channels in the intermediate image.
            out_planes (int): number of channels in the output image.
            kernel_size (Union[int,Tuple], optional): size of the convolving kernel. Defaults to (3, 3, 3).
            stride (Union[int,Tuple], optional): stride of the convolution. Defaults to 1.
            padding (Union[int,Tuple], optional): padding added to all six sides of the input. Defaults to 1.
            bias (bool, optional):  adds a learnable bias to the output. Defaults to False.
        """
        super(Convolution3D, self).__init__(
            in_channels=in_planes, 
            out_channels=out_planes,
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            bias=bias    
        )
    
    @staticmethod
    def get_downsample_stride(stride: int) -> Tuple[int, int, int]:
        """Convert stride of the convolution to tuple


        Args:
            stride (int): stride of the convolution

        Returns:
            Tuple[int, int, int]: downsample stride in tuple format
        """
        downsample_stride = (stride, stride, stride)
        return downsample_stride

class CustomBatchNorm3d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super(CustomBatchNorm3d, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.Tensor(num_features))
        self.bias = nn.Parameter(torch.Tensor(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.weight, 1)
        nn.init.constant_(self.bias, 0)

    def forward(self, x):
        if self.training:
            mean = x.mean(dim=(0, 2, 3, 4), keepdim=True)
            var = x.var(dim=(0, 2, 3, 4), unbiased=False, keepdim=True)
            n = x.numel() / x.size(1)
            unbiased_var = var * (n / (n - 1))
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean.squeeze()
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * unbiased_var.squeeze()
        else:
            mean = self.running_mean.view(1, -1, 1, 1, 1)
            var = self.running_var.view(1, -1, 1, 1, 1)
        x = (x - mean) / (var + self.eps).sqrt()
        x = x * self.weight.view(1, -1, 1, 1, 1) + self.bias.view(1, -1, 1, 1, 1)
        return x


class BasicBlock(nn.Module):
    """ Class      : 

        Arguments  : in_planes    (int - )
                     out_planes   (int - number of channels)
                     #kernel_size  (list of 2 tuples (D,H,W) - size of the convolving kernel for layers 1 and 2)
                     stride       (list of 2 tuples (D,H,W) - stride of the convolution for layers 1 and 2)
                     #padding      (list of 2 tuples (D,H,W) - padding added to all six sides of the input for layers 1 and 2)
                     #bias         (bool - True --> adds a learnable bias to the output)
                     conv_builder (class - Choose the convolution)
                     downsample   ()
    
        Attributes : forward    
    """
    expansion = 1
    def __init__(
            self, 
            in_planes: int, 
            out_planes: int, 
            conv_builder: Callable[..., nn.Module], 
            stride: Union[int,Tuple] = 1, 
            downsample: Optional[nn.Module] = None
        ):
        """Create the Basic Residual block for the ResNet model

        Args:
            in_planes (int): number of channels in the input image.
            out_planes (int): number of channels in the output image.
            conv_builder (Callable[..., nn.Module]): convolution builder to create the convolutional layers.
            stride (Union[int,Tuple], optional): stride of the convolution for layers 1 and 2. Defaults to 1.
            downsample (Optional[nn.Module], optional): Downsample the forwarded block to make residual possible. Defaults to None.
        """
        mid_planes = (in_planes * out_planes * 3 * 3 * 3) // (in_planes * 3 * 3 + 3 * out_planes)
        super(BasicBlock, self).__init__()
        
        self.conv1 = conv_builder(in_planes=in_planes, mid_planes=mid_planes, out_planes=out_planes, stride=stride)
        self.bn1 = nn.BatchNorm3d(out_planes)
        
        self.conv2 = conv_builder(in_planes=out_planes, mid_planes=mid_planes, out_planes=out_planes, stride=stride)
        self.bn2 = nn.BatchNorm3d(out_planes)
        
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pass the input through the block

        Args:
            x (torch.Tensor): input tensor

        Returns:
            torch.Tensor: output tensor
        """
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
    """ Class      : Create the Basic Residual block for the ResNet model
                     (Inherits of torch.nn.Model)

        Arguments  : in_planes    (int - number of channels in the input image)
                     out_planes   (int - number of channels)
                     #kernel_size  (list of 2 tuples (D,H,W) - size of the convolving kernel for layers 1 and 2)
                     stride       (list of 2 tuples (D,H,W) - stride of the convolution for layers 1 and 2)
                     #padding      (list of 2 tuples (D,H,W) - padding added to all six sides of the input for layers 1 and 2)
                     #bias         (bool - True --> adds a learnable bias to the output)
                     conv_builder (class - Choose the convolution)
                     downsample   ()
    
        Attributes : forward    
    """
    expansion = 4
    def __init__(
            self, 
            in_planes, 
            out_planes, 
            conv_builder, 
            stride=1, 
            downsample=None
        ):
        super(Bottleneck, self).__init__()
        
        midplanes = (in_planes * out_planes * 3 * 3 * 3) // (in_planes * 3 * 3 + 3 * out_planes)

        # 1x1x1
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_planes, out_planes, kernel_size=1, bias=False), 
            nn.BatchNorm3d(out_planes), 
            nn.ReLU(inplace=True)
        )
        # Second kernel
        self.conv2 = nn.Sequential(
            conv_builder(out_planes, out_planes, midplanes, stride), 
            nn.BatchNorm3d(out_planes), 
            nn.ReLU(inplace=True)
        )

        # 1x1x1
        self.conv3 = nn.Sequential(
            nn.Conv3d(out_planes, out_planes * self.expansion, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_planes * self.expansion),
        )
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

#TODO: add in_channels parameter
class BasicStem(nn.Sequential):
    def __init__(self):
        """Create the default conv-batchnorm-relu stem
        """
        super().__init__(
            nn.Conv3d(in_channels=3, out_channels=64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
            nn.BatchNorm3d(num_features=64),
            #CustomBatchNorm3d(num_features=64),
            nn.ReLU(inplace=True),
        )

class ResNetMultimodal(nn.Module):
    def __init__(
            self, 
            block: BasicBlock, 
            conv_makers: Sequence[Convolution3D], 
            layers: List[int], 
            stem: Callable[..., nn.Module], 
            num_classes: int, 
            fusion_method="average", 
            zero_init_residual: bool = False
        ):
        """Create the ResNet model

        Args:
            block (BasicBlock): a block of the ResNet model
            conv_makers (Sequence[Convolution3D]): a list of convolutional layers
            layers (List[int]): a list of number of blocks in each layer
            stem (Callabel[..., nn.Module]): the stem of the ResNet model
            num_classes (int): number of classes in the dataset
            zero_init_residual (bool, optional): If False, residual block will not be initialized to zero. Defaults to False.
        """
        super(ResNetMultimodal, self).__init__()
        self.num_classes = num_classes
        self.in_planes = 64
        self.fusion_method = fusion_method 

        # resnet layers for rgb modality
        self.stem_rgb = stem()        
        self.layer1_rgb = self.make_layer(block, conv_makers[0], 64, layers[0], stride=1)
        self.layer2_rgb = self.make_layer(block, conv_makers[1], 128, layers[1], stride=2)
        self.layer3_rgb = self.make_layer(block, conv_makers[2], 256, layers[2], stride=2)
        self.layer4_rgb = self.make_layer(block, conv_makers[3], 512, layers[3], stride=2)
        self.avgpool_rgb = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc_rgb = nn.Linear(512 * block.expansion, num_classes)
        
        # resnet layers for depth modality
        self.stem_depth = stem()        
        self.layer1_depth = self.make_layer(block, conv_makers[0], 64, layers[0], stride=1)
        self.layer2_depth = self.make_layer(block, conv_makers[1], 128, layers[1], stride=2)
        self.layer3_depth = self.make_layer(block, conv_makers[2], 256, layers[2], stride=2)
        self.layer4_depth = self.make_layer(block, conv_makers[3], 512, layers[3], stride=2)
        self.avgpool_depth = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc_depth = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)  

    def make_layer(self, block: BasicBlock, conv_builder: Convolution3D, out_planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        """Create a layer of the ResNet model

        Args:
            block (BasicBlock): a block of the ResNet model
            conv_builder (Convolution3D): convolution builder to create the convolutional layers
            out_planes (int): number of output channels
            blocks (int): number of blocks in the layer
            stride (int, optional): stride of the convolution. Defaults to 1.

        Returns:
            nn.Sequential: a layer of the ResNet model
        """
        downsample = None

        if stride != 1 or self.in_planes != out_planes * block.expansion:
            ds_stride = conv_builder.get_downsample_stride(stride)
            downsample = nn.Sequential(
                nn.Conv3d(self.in_planes, out_planes * block.expansion, kernel_size=1, stride=ds_stride, bias=False),
                nn.BatchNorm3d(out_planes * block.expansion),
                #CustomBatchNorm3d(out_planes * block.expansion),
                nn.MaxPool3d(kernel_size=1, stride=ds_stride, padding=0)
            )
        layers = []
        block_1 = block(in_planes=self.in_planes, out_planes=out_planes, conv_builder=conv_builder, stride=stride, downsample=downsample)
        layers.append(block_1)

        self.in_planes = out_planes * block.expansion
        for i in range(1, blocks):
            block_i = block(in_planes=self.in_planes, out_planes=out_planes, conv_builder=conv_builder)
            layers.append(block_i)

        return nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Forward the input through the network

        Args:
            x (torch.Tensor): input tensor

        Returns:
            torch.Tensor: output tensor
        """
        #########################################################################################################
        """_______________________________ batch = [rgb_videos, depth_videos] ________________________________"""
        #########################################################################################################
        rgb_video, depth_video = inputs

        ##############  RGB  ##############
        rgb_video = self.stem_rgb(rgb_video)
        rgb_video = self.layer1_rgb(rgb_video)
        rgb_video = self.layer2_rgb(rgb_video)
        rgb_video = self.layer3_rgb(rgb_video)
        rgb_video = self.layer4_rgb(rgb_video)
        rgb_video = self.avgpool_rgb(rgb_video)
        rgb_video = rgb_video.flatten(1)
        rgb_video = self.fc_rgb(rgb_video)

        ##############  Depth  ##############
        depth_video = self.stem_depth(depth_video)
        depth_video = self.layer1_depth(depth_video)
        depth_video = self.layer2_depth(depth_video)
        depth_video = self.layer3_depth(depth_video)
        depth_video = self.layer4_depth(depth_video)
        depth_video = self.avgpool_depth(depth_video)
        depth_video = depth_video.flatten(1)
        depth_video = self.fc_depth(depth_video)

        ### Average the outputs of RGB and Depth ###
        if self.fusion_method == "average":
            outputs = (rgb_video + depth_video) / 2.0
                    
        ### Maximum the outputs of RGB and Depth ###
        #outputs = torch.max(rgb_video, depth_video)
        
        return outputs