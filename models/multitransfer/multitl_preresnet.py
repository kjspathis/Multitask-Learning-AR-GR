import torch
import torch.nn as nn
import torchvision
from torchvision.models.video import r3d_18, R3D_18_Weights, r2plus1d_18, R2Plus1D_18_Weights
import sys 
from typing import Any, Callable, List, Optional, Sequence, Tuple, Type, Union, Dict

#from models.baseline.basic_resnet import Convolution3D, BasicBlock, Bottleneck, BasicStem, ResNet


#############################################################################################################################
###...................................... Simple ResNet for Pretrained Video .............................................###
#############################################################################################################################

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

class ResNet(nn.Module):
    def __init__(
            self, 
            block: BasicBlock, 
            conv_makers: Sequence[Convolution3D], 
            layers: List[int], 
            stem: Callable[..., nn.Module], 
            num_classes: int, 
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
        super(ResNet, self).__init__()
        self.num_classes = num_classes
        self.in_planes = 64

        self.stem = stem()        
        
        # self.conv1 = nn.Conv3d(in_channels=3, out_channels=64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        
        # self.conv1 = nn.Conv3d(in_channels=3, out_channels=64, kernel_size=(7, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        # self.bn1 = nn.BatchNorm3d(num_features=64)
        # self.relu = nn.ReLU(inplace=True)
        
        self.layer1 = self.make_layer(block, conv_makers[0], 64, layers[0], stride=1)
        self.layer2 = self.make_layer(block, conv_makers[1], 128, layers[1], stride=2)
        self.layer3 = self.make_layer(block, conv_makers[2], 256, layers[2], stride=2)
        self.layer4 = self.make_layer(block, conv_makers[3], 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward the input through the network

        Args:
            x (torch.Tensor): input tensor

        Returns:
            torch.Tensor: output tensor
        """
        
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

###########################################################################################################################
###...................................... MultiTransfer PretrainedResNetVideo ..........................................###
###########################################################################################################################

class PretrainedResNetVideoMultiTransfer(nn.Module):
    def __init__(
            self, 
            num_classes, 
            device,
            is_first_train='True',
            dataset_pretrained_model_chooser='',
            pretrained_model_path='',
            num_freeze_layers=3
        ):
        super(PretrainedResNetVideoMultiTransfer, self).__init__()
        
        self.num_classes = num_classes
        self.device = device
        self.num_freeze_layers = num_freeze_layers
        self.dataset_pretrained_model_chooser = dataset_pretrained_model_chooser

        if is_first_train == 'True':
            self.is_first_train = True
        elif is_first_train == 'False':
            self.is_first_train = False
        else:
            print('Not valid is_first_train value')
            sys.exit()
        
        if self.is_first_train == True:
            weights = R3D_18_Weights.DEFAULT
            self.model = r3d_18(weights=weights)
            num_features = self.model.fc.in_features
            self.model.fc = nn.Linear(num_features, num_classes)

            if self.num_freeze_layers > 0:
                self.freeze_layers()
        
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, 0.01)
                    nn.init.constant_(m.bias, 0)

        else:
            # if "pretrained_UCF101" in dataset_pretrained_model_chooser:
            #     previous_num_classes = 101 
            # elif "pretrained_NTURGBD" in dataset_pretrained_model_chooser:
            #     previous_num_classes = 120        
            # elif "pretrained_IsoGD" in dataset_pretrained_model_chooser:
            #     previous_num_classes = 249 
            # elif "pretrained_IsoGD_aug" in dataset_pretrained_model_chooser:
            #     previous_num_classes = 120 
            # elif "pretrained_NVGesture" in dataset_pretrained_model_chooser:
            #     previous_num_classes = 25 
            # elif "pretrained_NVGesture_aug" in dataset_pretrained_model_chooser:
            #     previous_num_classes = 120 
            # else:
            #     print("Dataset not supported in multitl_preresnet")
            #     sys.exit()

            # Choose the previous model name
            if "ucf101" in pretrained_model_path:
                previous_num_classes = 101 
            elif "nturgbd" in pretrained_model_path:
                previous_num_classes = 120
            elif "isogd_rgb" in pretrained_model_path:
                previous_num_classes = 249
            elif "isogd_depth" in pretrained_model_path:
                previous_num_classes = 249
            elif "nvgesture_rgb" in pretrained_model_path:
                previous_num_classes = 25 
            elif "nvgesture_depth" in pretrained_model_path:
                previous_num_classes = 25 
            elif "ucf101_isogd_rgb" in pretrained_model_path:
                previous_num_classes = 350
            elif "nturgbd_ar" in pretrained_model_path:
                previous_num_classes = 94
            elif "nturgbd_gr_isogd_rgb" in pretrained_model_path:
                previous_num_classes = 264
            elif "nturgbd_gr_nvgesture_rgb" in pretrained_model_path:
                previous_num_classes = 49
            else:
                print("Dataset not supported in multitl_preresnet")
                sys.exit()
            
            weights = R3D_18_Weights.DEFAULT
            self.model = r3d_18(weights=weights)
            num_features = self.model.fc.in_features
            self.model.fc = nn.Linear(num_features, previous_num_classes)
            
            # state_dict approach
            # checkpoint = torch.load('/models/pretrained_models/'+pretrained_model_path, map_location=self.device)
            # state_dict = checkpoint["state_dict"]
            # self.model.load_state_dict(state_dict)
            
            # no state_dict approach
            checkpoint = torch.load('/models/pretrained_models/'+pretrained_model_path, map_location=self.device)
            # Strip the "model." prefix from keys in the checkpoint
            new_checkpoint = {}
            for key in checkpoint.keys():
                new_key = key.replace('model.', '')  # Remove the 'model.' prefix
                new_checkpoint[new_key] = checkpoint[key]

            self.model.load_state_dict(new_checkpoint)

            num_features = self.model.fc.in_features
            #num_features_checkpoint = state_dict['fc.weight'].size(1)
            self.model.fc = nn.Linear(num_features, num_classes)
            
            if self.num_freeze_layers > 0:
                self.freeze_layers()
            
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

    def forward(self, x):
        x = self.model.stem(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        x = self.model.avgpool(x)
        x = x.flatten(1)
        x = self.model.fc(x)
        return x
    
