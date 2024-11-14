import math
import sys
import torch
from torch import nn
from typing import Callable, List, Sequence, Tuple, Union
from torchvision.models.video import r3d_18, R3D_18_Weights, r2plus1d_18, R2Plus1D_18_Weights

from models.baseline.basic_resnet import Convolution3D, BasicBlock, BasicStem, ResNet
from models.baseline.basic_convlstm import ConvLSTM


#################################################################################################################################################################
###                                                      Custom Hard Parameter Sharing                                                              ### start ###
#################################################################################################################################################################

class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()
        
    def forward(self, x):
        return x

def replace_module_with_identity(model, module_old_type, module_new_type):
    for name, module in model.named_children():
        if isinstance(module, module_old_type):
            setattr(model, name, module_new_type)
    return None

#TODO: Handle more than 1 Fully Connected Layers
class HardParameterSharingMTLModel(nn.Module):
    def __init__(
            self,
            model,
            input_size,
            task_outputs,
            pretrained=False,
        ) -> None:
        super().__init__()
        
        if pretrained:
            replace_module_with_identity(model=model.model, module_old_type=nn.Linear, module_new_type=Identity())
        else:
            replace_module_with_identity(model=model, module_old_type=nn.Linear, module_new_type=Identity())
        dummy_input = torch.randn(input_size)
        dummy_output = model(dummy_input)
        model_pre_fc_shape = dummy_output.size(1)
        
        #replace_module_with_identity(model=model, module_old_type=Identity, module_new_type=nn.ModuleList(module_list))
        self.model = model
        
        fc_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_per_task_i = nn.Linear(in_features=model_pre_fc_shape, out_features=task_classes)
            fc_per_tasks.append([str(task_id), fc_per_task_i])
        self.fc = nn.ModuleDict(fc_per_tasks)

    def forward(self, x):
        x = (self.model(x[0]), x[1])
        fc_layer = self.fc[x[1]]
        x = (fc_layer(x[0]), x[1])
        return x

#################################################################################################################################################################
###                                                      Custom Hard Parameter Sharing                                                                ### end ###
#################################################################################################################################################################

#################################################################################################################################################################
###                                                      Custom Hard Parameter Sharing ResNet                                                       ### start ###
#################################################################################################################################################################

class HPSResNet(nn.Module):
    def __init__(
            self,
            task_outputs,
            block: BasicBlock, 
            conv_makers: Sequence[Convolution3D], 
            layers: List[int], 
            stem: Callable[..., nn.Module], 
        ) -> None:
        super().__init__()
        
        self.in_planes = 64
        self.stem = stem()        
        self.layer1 = self.make_layer(block, conv_makers[0], 64, layers[0], stride=1)
        self.layer2 = self.make_layer(block, conv_makers[1], 128, layers[1], stride=2)
        self.layer3 = self.make_layer(block, conv_makers[2], 256, layers[2], stride=2)
        self.layer4 = self.make_layer(block, conv_makers[3], 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        fc_layers_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_task_i = nn.Linear(512 * block.expansion, task_classes)
            fc_layers_per_tasks.append([str(task_id), fc_task_i])        
        self.fc = nn.ModuleDict(fc_layers_per_tasks)
        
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

    def make_layer(self, block: BasicBlock, conv_builder: Convolution3D, out_planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None

        if stride != 1 or self.in_planes != out_planes * block.expansion:
            ds_stride = conv_builder.get_downsample_stride(stride)
            downsample = nn.Sequential(
                nn.Conv3d(self.in_planes, out_planes * block.expansion, kernel_size=1, stride=ds_stride, bias=False),
                nn.BatchNorm3d(out_planes * block.expansion),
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
        x, task = x
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc[str(task)](x)
        x = (x, task)
        return x
    
#################################################################################################################################################################
###                                                      Custom Hard Parameter Sharing ResNet                                                         ### end ###
#################################################################################################################################################################

#################################################################################################################################################################
###                                                Custom Hard Parameter Sharing Pretrained ResNet                                                  ### start ###
#################################################################################################################################################################

class HPSPretrainedResNet(nn.Module):
    def __init__(
            self,
            task_outputs: dict,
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
        
        num_features = self.model.fc.in_features
        fc_layers_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_task_i = nn.Linear(num_features, task_classes)
            fc_layers_per_tasks.append([str(task_id), fc_task_i])        
        self.fc = nn.ModuleDict(fc_layers_per_tasks)

        # nn.init.kaiming_normal_(self.model.fc.weight)
        # if self.model.fc.bias is not None:
        #     nn.init.constant_(self.model.fc.bias, 0)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, task = x
        x = self.model.stem(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        x = self.model.avgpool(x)
        x = x.flatten(1)
        x = self.fc[str(task)](x)
        x = (x, task)
        return x
    
#################################################################################################################################################################
###                                                 Custom Hard Parameter Sharing Pretrained ResNet                                                   ### end ###
#################################################################################################################################################################

#################################################################################################################################################################
###                                     Custom Hard Parameter Sharing Pretrained ResNet for Multimodal Late Fusion                                  ### start ###
#################################################################################################################################################################

class HPSPretrainedResNetMultimodal(nn.Module):
    def __init__(
            self,
            task_outputs: dict,
            device: torch.device,
            dataset_pretrained_model_chooser: str,
            pretrained_model_path: str,
            num_freeze_layers: int = 3, 
            fusion_method: str = "average"
        ) -> None:
        super().__init__()
        
        self.device = device
        self.num_freeze_layers = num_freeze_layers
        self.dataset_pretrained_model_chooser = dataset_pretrained_model_chooser
        self.fusion_method = fusion_method
        
        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if "r3d18" in dataset_pretrained_model_chooser:
                weights = R3D_18_Weights.DEFAULT
                self.model = r3d_18(weights=weights)
        
        if "pretrained_Kinetics" in dataset_pretrained_model_chooser:
            if self.num_freeze_layers > 0:
                self.freeze_layers()
        
        ##### 0 : RGB, 1 : Depth #####
        num_features = self.model.fc.in_features
        fc_layers_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_task_i = nn.Linear(num_features, task_classes)
            fc_layers_per_tasks.append([str(task_id), fc_task_i])        
        self.fc = nn.ModuleDict(fc_layers_per_tasks)

        # num_features = self.model.fc.in_features
        # fc_layers_per_tasks = [
        #     ["rgb", nn.Linear(num_features, task_outputs["rgb"])],
        #     ["depth", nn.Linear(num_features, task_outputs["depth"])]
        # ]
        # self.fc = nn.ModuleDict(fc_layers_per_tasks)

        # nn.init.kaiming_normal_(self.model.fc.weight)
        # if self.model.fc.bias is not None:
        #     nn.init.constant_(self.model.fc.bias, 0)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            # batch = [video, task]
            x, task = x
            x = self.model.stem(x)
            x = self.model.layer1(x)
            x = self.model.layer2(x)
            x = self.model.layer3(x)
            x = self.model.layer4(x)
            x = self.model.avgpool(x)
            x = x.flatten(1)
            x = self.fc[str(task)](x)
            x = (x, task)
        else:
            # batch = [rgb_videos, depth_videos]
            rgb_video, depth_video = x

            ##############  RGB  ##############
            rgb_video = self.model.stem(rgb_video)
            rgb_video = self.model.layer1(rgb_video)
            rgb_video = self.model.layer2(rgb_video)
            rgb_video = self.model.layer3(rgb_video)
            rgb_video = self.model.layer4(rgb_video)
            rgb_video = self.model.avgpool(rgb_video)
            rgb_video = rgb_video.flatten(1)
            rgb_video = self.fc["0"](rgb_video)

            ##############  Depth  ##############
            depth_video = self.model.stem(depth_video)
            depth_video = self.model.layer1(depth_video)
            depth_video = self.model.layer2(depth_video)
            depth_video = self.model.layer3(depth_video)
            depth_video = self.model.layer4(depth_video)
            depth_video = self.model.avgpool(depth_video)
            depth_video = depth_video.flatten(1)
            depth_video = self.fc["1"](depth_video)

            ### Average the outputs of RGB and Depth ###
            if self.fusion_method == "average":
                x = (rgb_video + depth_video) / 2.0
            
            ### Maximum the outputs of RGB and Depth ###
            #outputs = torch.max(rgb_video, depth_video)

        return x

#################################################################################################################################################################
###                                     Custom Hard Parameter Sharing Pretrained ResNet for Multimodal Late Fusion                                    ### end ###
#################################################################################################################################################################

#################################################################################################################################################################
###                                                      Custom Hard Parameter Sharing ConvLSTM                                                     ### start ###
#################################################################################################################################################################

class Convolution3D_(nn.Conv3d):
    def __init__(
            self, 
            in_planes: int, 
            out_planes: int, 
            kernel_size : Union[int,Tuple] = (3, 3, 3), 
            stride: Union[int,Tuple] = (1, 1, 1),
            padding: Union[int,Tuple] = (1, 1, 1), 
            bias: bool = False
        ):
        super(Convolution3D_, self).__init__(
            in_channels=in_planes, 
            out_channels=out_planes,
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            bias=bias    
        )

class HPSConvLSTM3D(nn.Module):
    def __init__(
            self,
            task_outputs,
            in_channels
        ) -> None:
        super().__init__()
        
        self.in_channels = in_channels
        self.out_pool_size = [7, 4, 2, 1]

        self.layer_1 = nn.Sequential(
            Convolution3D_(in_planes=in_channels, out_planes=64),
            nn.BatchNorm3d(num_features=64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        )

        self.layer_2 = nn.Sequential(
            Convolution3D_(in_planes=64, out_planes=128),
            nn.BatchNorm3d(num_features=128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )

        self.layer_3 = nn.Sequential(
            Convolution3D_(in_planes=128, out_planes=256),
            Convolution3D_(in_planes=256, out_planes=256),
            nn.BatchNorm3d(num_features=256),
            nn.ReLU(inplace=True)
        )

        lstm_input_dim = 256  
        self.conv_lstm_1 = ConvLSTM(
            input_dim=lstm_input_dim,  
            hidden_dim=256,  
            kernel_size=(3,3),  
            num_layers=1  
        )

        self.conv_lstm_2 = ConvLSTM(
            input_dim=256,  
            hidden_dim=384,  
            kernel_size=(3,3),  
            num_layers=1  
        )

        fc_layers_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            fc_task_i = nn.Linear(26880, task_classes)
            fc_layers_per_tasks.append([str(task_id), fc_task_i])        
        self.fc = nn.ModuleDict(fc_layers_per_tasks)
    
    def spatial_pyramid_pool(self, previous_conv):
        batch_size, num_channels, previous_conv_height, previous_conv_width = previous_conv.size()

        out_pool = []
        for size in self.out_pool_size:
            h_wid = int(math.ceil(previous_conv_height / size))
            w_wid = int(math.ceil(previous_conv_width / size))
            h_pad = (h_wid * size - previous_conv_height + 1) // 2
            w_pad = (w_wid * size - previous_conv_width + 1) // 2
            maxpool = nn.MaxPool2d((h_wid, w_wid), stride=(h_wid, w_wid), padding=(h_pad, w_pad))
            x = maxpool(previous_conv)
            spp = x.view(batch_size, -1)
            out_pool.append(spp)

        return torch.cat(out_pool, dim=1) 

    def forward(self, x):
        x, task = x
        x = self.layer_1(x)            
        x = self.layer_2(x)            
        x = self.layer_3(x)            
        x = x.permute(0, 2, 1, 3, 4)
        x, _ = self.conv_lstm_1(x)     
        x = x[0]
        _, last_states = self.conv_lstm_2(x)
        x = last_states[0][0]
        x = self.spatial_pyramid_pool(x)
        x = self.fc[str(task)](x)
        x = (x, task)
        return x
    
#################################################################################################################################################################
###                                                      Custom Hard Parameter Sharing ConvLSTM                                                       ### end ###
#################################################################################################################################################################

#################################################################################################################################################################
###                                                         Custom Hard Parameter Sharing C3D                                                       ### start ###
#################################################################################################################################################################

class HPSC3D(nn.Module):
    def __init__(
            self,
            task_outputs,
            in_channels
        ) -> None:
        super().__init__()
        
        self.in_channels = in_channels
        
        # self.conv_1 = Convolution3D(in_planes=self.in_channels, out_planes=64)
        # self.pool_1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.layer_1 = nn.Sequential(
            Convolution3D_(in_planes=self.in_channels, out_planes=64),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        )

        # self.conv_2 = Convolution3D(in_planes=64, out_planes=128)
        # self.pool_2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.layer_2 = nn.Sequential(
            Convolution3D_(in_planes=64, out_planes=128),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        
        # self.conv_3a = Convolution3D(in_planes=128, out_planes=256)
        # self.conv_3b = Convolution3D(in_planes=256, out_planes=256)
        # self.pool_3 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))        
        self.layer_3 = nn.Sequential(
            Convolution3D_(in_planes=128, out_planes=256),
            Convolution3D_(in_planes=256, out_planes=256),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        
        # self.conv_4a = Convolution3D(in_planes=256, out_planes=512)
        # self.conv_4b = Convolution3D(in_planes=512, out_planes=512)
        # self.pool_4 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.layer_4 = nn.Sequential(
            Convolution3D_(in_planes=256, out_planes=512),
            Convolution3D_(in_planes=512, out_planes=512),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )

        # self.conv_5a = Convolution3D(in_planes=512, out_planes=512)
        # self.conv_5b = Convolution3D(in_planes=512, out_planes=512)
        # self.pool_5 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.layer_5 = nn.Sequential(
            Convolution3D_(in_planes=512, out_planes=512),
            Convolution3D_(in_planes=512, out_planes=512),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )

        # out_dim = 16384
        out_dim = 9216
        layer_output_per_tasks = []
        for task_id, task_classes in task_outputs.items():
            layer_output_task_i = nn.Sequential(
                nn.Linear(in_features=out_dim, out_features=4096),
                nn.Linear(in_features=4096, out_features=task_classes),
                nn.Softmax(dim=1)
            )
            layer_output_per_tasks.append([str(task_id), layer_output_task_i])
        self.layer_output = nn.ModuleDict(layer_output_per_tasks)

    def forward(self, x):
        x, task = x
        x = self.layer_1(x)            
        x = self.layer_2(x)            
        x = self.layer_3(x)   
        x = self.layer_4(x)
        x = self.layer_5(x)
        x = x.flatten(1)
        x = self.layer_output[str(task)](x)
        x = (x, task)
        return x
    
#################################################################################################################################################################
###                                                         Custom Hard Parameter Sharing C3D                                                         ### end ###
#################################################################################################################################################################
