import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import math
from functools import partial
from collections import OrderedDict 
import sys

__all__ = [
    'ResNet', 'resnet10', 'resnet18', 'resnet34', 'resnet50', 'resnet101',
    'resnet152', 'resnet200'
]


def conv3x3x3(in_planes, out_planes, stride=1):
    # 3x3x3 convolution with padding
    return nn.Conv3d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False)

# def downsample_basic_block(x, planes, stride, device=None):
#     """
#     Downsamples the input tensor `x` and pads it with zeros to match the specified `planes`.
    
#     Args:
#         x (torch.Tensor): Input tensor.
#         planes (int): Number of output planes (channels).
#         stride (int): Stride for the pooling operation.
#         device (torch.device, optional): Device on which to perform the operation. 
#                                          Defaults to the device of `x`.
    
#     Returns:
#         torch.Tensor: The downsampled and padded tensor.
#     """
#     # Use the device of x if no device is explicitly provided
#     if device is None:
#         device = x.device

#     # Perform average pooling
#     out = F.avg_pool3d(x, kernel_size=1, stride=stride)

#     # Create zero_pads on the correct device
#     zero_pads = torch.zeros(
#         out.size(0), planes - out.size(1), out.size(2), out.size(3), out.size(4),
#         device=device
#     )

#     # Concatenate the original tensor and zero_pads
#     out = torch.cat([out, zero_pads], dim=1)

#     return out


def downsample_basic_block(x, planes, stride, device):
    out = F.avg_pool3d(x, kernel_size=1, stride=stride)
    zero_pads = torch.Tensor(
        out.size(0), planes - out.size(1), out.size(2), out.size(3),
        out.size(4)).zero_()
    if isinstance(out.data, torch.cuda.FloatTensor):
        # zero_pads = zero_pads.cuda()
        zero_pads = zero_pads.to(device)
    out = Variable(torch.cat([out.data, zero_pads], dim=1))
    return out


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3x3(inplanes, planes, stride)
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

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = nn.Conv3d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(planes * 4)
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


class ResNet400(nn.Module):

    def __init__(self,
                 block,
                 layers,
                 sample_size,
                 sample_duration,
                 device,
                 shortcut_type='A',
                 num_classes=400):
        self.inplanes = 64
        super(ResNet400, self).__init__()
        self.device = device
        self.conv1 = nn.Conv3d(3, 64, kernel_size=7, stride=(1, 2, 2), padding=(3, 3, 3), bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(3, 3, 3), stride=2, padding=1)
        
        self.layer1 = self._make_layer(block, 64, layers[0], shortcut_type)
        self.layer2 = self._make_layer(block, 128, layers[1], shortcut_type, stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], shortcut_type, stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], shortcut_type, stride=2)
        
        last_duration = int(math.ceil(sample_duration / 16))
        last_size = int(math.ceil(sample_size / 32))
        
        self.avgpool = nn.AvgPool3d((last_duration, last_size, last_size), stride=1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                m.weight = nn.init.kaiming_normal(m.weight, mode='fan_out')
            elif isinstance(m, nn.BatchNorm3d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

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

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)

        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x

def get_fine_tuning_parameters(model, ft_begin_index):
    if ft_begin_index == 0:
        return model.parameters()

    ft_module_names = []
    for i in range(ft_begin_index, 5):
        ft_module_names.append('layer{}'.format(i))
    ft_module_names.append('fc')

    parameters = []
    for k, v in model.named_parameters():
        for ft_module in ft_module_names:
            if ft_module in k:
                parameters.append({'params': v})
                break
        else:
            parameters.append({'params': v, 'lr': 0.0})

    return parameters

def generate_model(
        model_depth, 
        device,
        n_classes=400,
        resnet_shortcut='A', 
        sample_size=112, 
        sample_duration=32,
        **kwargs
    ):
    """
    Generates the ResNet model

    Args:
        model_depth (int) :  
        n_classes (int) :  
        resnet_shortcut (str) :  
        sample_size (int) : Height and width of inputs (112).
        sample_duration (int) : Temporal duration of inputs (n_frames).
        pretrain_path () : 
    """
    assert model_depth in [10, 18, 34, 50, 101, 152, 200]

    if model_depth == 10:
        model = ResNet400(
            block=BasicBlock, 
            layers=[1, 1, 1, 1], 
            sample_size=sample_size,
            sample_duration=sample_duration,
            device=device,
            shortcut_type=resnet_shortcut,
            num_classes=n_classes,  
        )
    elif model_depth == 18:
        model = ResNet400(
            block=BasicBlock, 
            layers=[2, 2, 2, 2],  
            sample_size=sample_size,
            sample_duration=sample_duration,
            device=device,
            shortcut_type=resnet_shortcut,
            num_classes=n_classes,  
        )
    elif model_depth == 34:
        model = ResNet400(
            block=BasicBlock, 
            layers=[3, 4, 6, 3], 
            sample_size=sample_size,
            sample_duration=sample_duration,
            device=device,
            shortcut_type=resnet_shortcut,
            num_classes=n_classes,  
        )
    elif model_depth == 50:
        model = ResNet400(
            block=Bottleneck, 
            layers=[3, 4, 6, 3], 
            sample_size=sample_size,
            sample_duration=sample_duration,
            device=device,
            shortcut_type=resnet_shortcut,
            num_classes=n_classes,  
        )
    elif model_depth == 101:
        model = ResNet400(
            block=Bottleneck, 
            layers=[3, 4, 23, 3], 
            sample_size=sample_size,
            sample_duration=sample_duration,
            device=device,
            shortcut_type=resnet_shortcut,
            num_classes=n_classes,  
        )
    elif model_depth == 152:
        model = ResNet400(
            block=Bottleneck, 
            layers=[3, 8, 36, 3], 
            sample_size=sample_size,
            sample_duration=sample_duration,
            device=device,
            shortcut_type=resnet_shortcut,
            num_classes=n_classes,  
        )
    elif model_depth == 200:
        model = ResNet400(
            block=Bottleneck, 
            layers=[3, 24, 36, 3], 
            sample_size=sample_size,
            sample_duration=sample_duration,
            device=device,
            shortcut_type=resnet_shortcut,
            num_classes=n_classes,  
        )
    else:
        print("Model depth out of scope! Options are [10, 18, 34, 50, 101, 152, 200]")
    
    # print('loading pretrained model {}'.format(pretrain_path))
    # pretrain = torch.load(pretrain_path)
    # # assert arch == pretrain['arch'] # arch = '{}-{}'.format(opt.model, opt.model_depth)

    # model.load_state_dict(pretrain['state_dict'])

    # model.module.fc = nn.Linear(model.module.fc.in_features, n_finetune_classes)
    
    # # parser.add_argument(
    # #     '--ft_begin_index',
    # #     default=0,
    # #     type=int,
    # #     help='Begin block index of fine-tuning')
    # parameters = get_fine_tuning_parameters(model, ft_begin_index)
    # return model, parameters
    return model

#TODO: Obviously you need to fix the class for the models pretrained on the Kinetics 700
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
        
        resnet_shortcut = 'A'
        if model_depth == 18 or model_depth == 34 :
            resnet_shortcut = 'A'
        else:
            resnet_shortcut = 'B'
   
        self.model = generate_model(
            model_depth=model_depth,
            shortcut_type=resnet_shortcut,
            device=self.device
        )

        #print("the model \n", self.model)
        #sys.exit()     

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

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        
        self.print_grad_status() 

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
        x = self.model(x)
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
    model = PreTrainedResNetVideo700(num_classes=101, model_depth=18, pretrained_model_path="/gpu-data/pretrained_models/resnet-18-kinetics.pth", num_freeze_layers=3, device=device)
    #print(model)
    x = torch.randn(1, 3, 32, 112, 112)
    y = model(x)
    print(y.size())

########################################################################

# class pretrainedResnet(nn.Module):
#     def __init__(self, model_depth, num_classes, ft_begin_index=0, pretrain_path=None):
#         super(pretrainedResnet, self).__init__()
#         self.model = self._generate_resnet(model_depth, num_classes)

#         if pretrain_path:
#             print(f"Loading pretrained weights from {pretrain_path}")
#             pretrain = torch.load(pretrain_path)
#             self.model.load_state_dict(pretrain['state_dict'])

#         # Modify the final fully connected layer for the new number of classes
#         self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

#         # Freeze layers if ft_begin_index > 0
#         if ft_begin_index > 0:
#             self._freeze_layers(ft_begin_index)

#     def _generate_resnet(self, model_depth, num_classes):
#         if model_depth == 10:
#             return resnet10(num_classes=num_classes)
#         elif model_depth == 18:
#             return resnet18(num_classes=num_classes)
#         elif model_depth == 34:
#             return resnet34(num_classes=num_classes)
#         elif model_depth == 50:
#             return resnet50(num_classes=num_classes)
#         elif model_depth == 101:
#             return resnet101(num_classes=num_classes)
#         elif model_depth == 152:
#             return resnet152(num_classes=num_classes)
#         elif model_depth == 200:
#             return resnet200(num_classes=num_classes)
#         else:
#             raise ValueError("Invalid model depth. Choose from [10, 18, 34, 50, 101, 152, 200]")

#     def _freeze_layers(self, ft_begin_index):
#         # Freeze all layers before the ft_begin_index
#         for name, param in self.model.named_parameters():
#             if any(f'layer{i}' in name for i in range(1, ft_begin_index)):
#                 param.requires_grad = False

#     def forward(self, x):
#         return self.model(x)

