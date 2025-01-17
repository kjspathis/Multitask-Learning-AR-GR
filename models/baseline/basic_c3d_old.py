##########################################################################################
###                Basic C3D model for action recognition from quo vadis               ###
### https://github.com/open-mmlab/mmaction2/blob/main/mmaction/models/backbones/c3d.py ###
##########################################################################################

import torch
import math
import torch.nn as nn
from typing import Union, Tuple

class Convolution3D(nn.Conv3d):
    def __init__(
            self, 
            in_planes: int, 
            out_planes: int, 
            kernel_size : Union[int,Tuple] = (3, 3, 3), 
            stride: Union[int,Tuple] = (1, 1, 1),
            padding: Union[int,Tuple] = (1, 1, 1), 
            bias: bool = False
        ):
        super(Convolution3D, self).__init__(
            in_channels=in_planes, 
            out_channels=out_planes,
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            bias=bias    
        )

######################################################################################################################################

class C3DSimple(nn.Module):
    def __init__(
            self,
            in_channels,
            num_classes
            ) -> None:
        super(C3DSimple, self).__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes
        
        # self.conv_1 = Convolution3D(in_planes=self.in_channels, out_planes=64)
        # self.pool_1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.layer_1 = nn.Sequential(
            Convolution3D(in_planes=self.in_channels, out_planes=64),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        )

        # self.conv_2 = Convolution3D(in_planes=64, out_planes=128)
        # self.pool_2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.layer_2 = nn.Sequential(
            Convolution3D(in_planes=64, out_planes=128),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        
        # self.conv_3a = Convolution3D(in_planes=128, out_planes=256)
        # self.conv_3b = Convolution3D(in_planes=256, out_planes=256)
        # self.pool_3 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))        
        self.layer_3 = nn.Sequential(
            Convolution3D(in_planes=128, out_planes=256),
            Convolution3D(in_planes=256, out_planes=256),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        
        # self.conv_4a = Convolution3D(in_planes=256, out_planes=512)
        # self.conv_4b = Convolution3D(in_planes=512, out_planes=512)
        # self.pool_4 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.layer_4 = nn.Sequential(
            Convolution3D(in_planes=256, out_planes=512),
            Convolution3D(in_planes=512, out_planes=512),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )

        # self.conv_5a = Convolution3D(in_planes=512, out_planes=512)
        # self.conv_5b = Convolution3D(in_planes=512, out_planes=512)
        # self.pool_5 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.layer_5 = nn.Sequential(
            Convolution3D(in_planes=512, out_planes=512),
            Convolution3D(in_planes=512, out_planes=512),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )

        #out_dim = 16384
        out_dim = out_dim = 9216
        # self.fc_1 = nn.Linear(in_features=out_dim, out_features=4096)
        # self.fc_2 = nn.Linear(in_features=4096, out_features=self.num_classes)
        # self.softmax = nn.Softmax(dim=1)
        self.layer_output = nn.Sequential(
            nn.Linear(in_features=out_dim, out_features=4096),
            nn.Linear(in_features=4096, out_features=self.num_classes),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
                                            # x shape input torch.Size([4, 3, 32, 112, 112])
        x = self.layer_1(x)                 # x shape layer 1 torch.Size([4, 64, 32, 56, 56])
        x = self.layer_2(x)                 # x shape layer 2 torch.Size([4, 128, 16, 28, 28])
        x = self.layer_3(x)                 # x shape layer 3 torch.Size([4, 256, 8, 14, 14])
        x = self.layer_4(x)                 # x shape layer 4 torch.Size([4, 512, 4, 7, 7])
        x = self.layer_5(x)                 # x shape layer 5 torch.Size([4, 512, 2, 3, 3])
        x = x.flatten(1)                    # x shape flattern torch.Size([4, 9216])
        x = self.layer_output(x)            # x shape layer ouput torch.Size([4, num_classes])
        return x

######################################################################################################################################

class C3DBasic(nn.Module):
    def __init__(
            self,
            in_channels: int,
            num_classes: int,
            dropout_ratio: float = 0.5,
        ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        #self.out_pool_size = [7, 4, 2, 1]
        self.out_pool_size = [4, 2, 1]

        # Convolution layers
        self.conv_1 = Convolution3D(in_planes=in_channels, out_planes=64)
        self.bn_1 = nn.BatchNorm3d(num_features=64)
        #self.relu = nn.ReLU(inplace=True)
        self.pool_1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.conv_2 = Convolution3D(in_planes=64, out_planes=128)
        self.bn_2 = nn.BatchNorm3d(num_features=128)
        #self.relu = nn.ReLU(inplace=True)
        self.pool_2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

        self.conv_3a = Convolution3D(in_planes=128, out_planes=256)
        self.conv_3b = Convolution3D(in_planes=256, out_planes=256)
        self.bn_3 = nn.BatchNorm3d(num_features=256)

        #out_dim = 512 * 3 * 3 * 3 --> 16x16384 and 13824x4096
        # 16x16384 = batch_size x out_dim
        #out_dim = 16384
        out_dim = 286720 # for self.out_pool_size = [7, 4, 2, 1]
        out_dim = 86016 # for self.out_pool_size = [4, 2, 1]
        self.fc_1 = nn.Linear(in_features=out_dim, out_features=4096)
        self.fc_2 = nn.Linear(in_features=4096, out_features=num_classes)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_ratio)
    
    def spatial_pyramid_pool(self, previous_conv):
    
        batch_size, num_frames, num_channels, previous_conv_height, previous_conv_width = previous_conv.size()

        spp_list = []
        for i in range(num_frames):
            frame = previous_conv[:,i,:,:,:]    # torch.Size([bs, 3, 112, 112])
            for i in range(len(self.out_pool_size)):
                h_wid = int(math.ceil(previous_conv_height / self.out_pool_size[i]))
                w_wid = int(math.ceil(previous_conv_width / self.out_pool_size[i]))
                
                h_pad = (h_wid*self.out_pool_size[i] - previous_conv_height + 1) // 2
                w_pad = (w_wid*self.out_pool_size[i] - previous_conv_width + 1) // 2
                
                maxpool = nn.MaxPool2d((h_wid, w_wid), stride=(h_wid, w_wid), padding=(h_pad, w_pad))
                x = maxpool(frame)
                
                spp = x.view(batch_size, -1)
                spp_list.append(spp)
        
        spp_out = torch.cat(spp_list, dim=1)
        return spp_out
    
    def forward(self, x):
        x = self.conv_1(x)                  # Conv1 shape: torch.Size([bs, 64, 32, 112, 112])          
        x = self.bn_1(x)                    # BN1 shape: torch.Size([bs, 64, 32, 112, 112])
        x = self.relu(x)                    # ReLU shape: torch.Size([bs, 64, 32, 112, 112])
        x = self.pool_1(x)                  # Pool1 shape: torch.Size([bs, 64, 32, 56, 56])

        x = self.conv_2(x)                  # Conv2 shape: torch.Size([bs, 128, 32, 56, 56])
        x = self.bn_2(x)                    # BN2 shape: torch.Size([bs, 128, 32, 56, 56])
        x = self.relu(x)                    # ReLU shape: torch.Size([bs, 128, 32, 56, 56])
        x = self.pool_2(x)                  # Pool2 shape: torch.Size([bs, 128, 16, 28, 28])

        x = self.conv_3a(x)                 # Conv3a shape: torch.Size([bs, 256, 16, 28, 28])
        x = self.conv_3b(x)                 # Conv3b shape: torch.Size([bs, 256, 16, 28, 28])
        x = self.bn_3(x)                    # BN3 shape: torch.Size([bs, 256, 16, 28, 28])
        x = self.relu(x)                    # ReLU shape: torch.Size([bs, 256, 16, 28, 28])

        x = x.permute(0, 2, 1, 3, 4)        # Permute shape: torch.Size([bs, 16, 256, 28, 28])
        x = self.spatial_pyramid_pool(x)    # SPP shape: torch.Size([bs, 8704])

        x = self.relu(self.fc_1(x))         # FC1 shape: torch.Size([bs, 4096])
        #x = self.dropout(x)                # Dropout shape: torch.Size([bs, 4096])
        x = self.fc_2(x)                    # FC2 shape: torch.Size([bs, 101])
        return x

######################################################################################################################################

# class C3DBasic(nn.Module):
#     def __init__(
#             self,
#             in_channels: int,
#             num_classes: int,
#             dropout_ratio: float = 0.5,
#         ) -> None:
#         super().__init__()
#         self.in_channels = in_channels
#         self.num_classes = num_classes

#         self.conv_1 = Convolution3D(in_planes=in_channels, out_planes=64)
#         self.pool_1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

#         self.conv_2 = Convolution3D(in_planes=64, out_planes=128)
#         self.pool_2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

#         self.conv_3a = Convolution3D(in_planes=128, out_planes=256)
#         self.conv_3b = Convolution3D(in_planes=256, out_planes=256)
#         self.pool_3 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

#         self.conv_4a = Convolution3D(in_planes=256, out_planes=512)
#         self.conv_4b = Convolution3D(in_planes=512, out_planes=512)
#         self.pool_4 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

#         self.conv_5a = Convolution3D(in_planes=512, out_planes=512)
#         self.conv_5b = Convolution3D(in_planes=512, out_planes=512)
#         self.pool_5 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=(0, 1, 1))

#         #out_dim = 512 * 3 * 3 * 3 --> 16x16384 and 13824x4096
#         # 16x16384 = batch_size x out_dim
#         out_dim = 16384
#         self.fc_1 = nn.Linear(in_features=out_dim, out_features=4096)
#         self.fc_2 = nn.Linear(in_features=4096, out_features=num_classes)

#         self.relu = nn.ReLU()
#         self.dropout = nn.Dropout(p=dropout_ratio)
        
#     def spatial_pyramid_pool(self, previous_conv):
#         num_sample, num_channels, previous_conv_height, previous_conv_width = previous_conv.size()

#         out_pool = []
#         for size in self.out_pool_size:
#             h_wid = int(math.ceil(previous_conv_height / size))
#             w_wid = int(math.ceil(previous_conv_width / size))
#             h_pad = (h_wid * size - previous_conv_height + 1) // 2
#             w_pad = (w_wid * size - previous_conv_width + 1) // 2
#             maxpool = nn.MaxPool2d((h_wid, w_wid), stride=(h_wid, w_wid), padding=(h_pad, w_pad))
#             x = maxpool(previous_conv)
#             spp = x.view(num_sample, -1)
#             out_pool.append(spp)

#         return torch.cat(out_pool, dim=1)
    
#     def forward(self, x):
#         x = self.conv_1(x)
#         x = self.pool_1(x)

#         x = self.conv_2(x)
#         x = self.pool_2(x)

#         x = self.conv_3a(x)
#         x = self.conv_3b(x)
#         x = self.pool_3(x)

#         x = self.conv_4a(x)
#         x = self.conv_4b(x)
#         x = self.pool_4(x)

#         x = self.conv_5a(x)
#         x = self.conv_5b(x)
#         x = self.pool_5(x)

#         x = x.flatten(start_dim=1)
#         x = self.relu(self.fc_1(x))
#         x = self.dropout(x)
#         x = self.relu(self.fc_2(x))

#         return x

######################################################################################################################################
###_________________________________________ Another Spatial Pyramid Pool Video Approach __________________________________________###
######################################################################################################################################

# def spatial_pyramid_pool_video(
#         previous_conv,
#         out_pool_size
#     ):
#     batch_size, num_frames, num_channels, previous_conv_height, previous_conv_width = previous_conv.size()

#     spp_list = []
#     for frame in range(num_frames):
#         video_frames_list = []
#         for i in range(len(out_pool_size)):
#             h_wid = int(math.ceil(previous_conv_height / out_pool_size[i]))
#             w_wid = int(math.ceil(previous_conv_width / out_pool_size[i]))
            
#             h_pad = (h_wid*out_pool_size[i] - previous_conv_height + 1)/2
#             w_pad = (w_wid*out_pool_size[i] - previous_conv_width + 1)/2
            
#             maxpool = nn.MaxPool2d((h_wid, w_wid), stride=(h_wid, w_wid), padding=(h_pad, w_pad))
#             x = maxpool(previous_conv)
#             spp = x.view(num_frames, -1)
#             video_frames_list.append(x)
#         video_frames_cat = torch.cat(video_frames_list, dim=1)
#         spp_list.append(video_frames_cat)
#     spp = torch.stack(spp_list, dim=1)
#     return spp
