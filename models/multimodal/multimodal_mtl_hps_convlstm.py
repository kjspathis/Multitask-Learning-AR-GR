import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.parameter import Parameter
from torch.nn.init import xavier_normal
from typing import Union, Tuple


class AverageLayer(nn.Module):
    def forward(self, x):
        return x.mean(dim=-1)

class MaxLayer(nn.Module):
    def forward(self, x):
        return x.max(dim=-1)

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

class ConvLSTMCell(nn.Module):

    def __init__(self, input_dim, hidden_dim, kernel_size, bias):
        """
        Initialize ConvLSTM cell.

        Parameters
        ----------
        input_dim: int
            Number of channels of input tensor.
        hidden_dim: int
            Number of channels of hidden state.
        kernel_size: (int, int)
            Size of the convolutional kernel.
        bias: bool
            Whether or not to add the bias.
        """

        super(ConvLSTMCell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.kernel_size = kernel_size
        self.padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.bias = bias

        self.conv = nn.Conv2d(
            in_channels=self.input_dim + self.hidden_dim,
            out_channels=4 * self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias
        )

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state

        combined = torch.cat([input_tensor, h_cur], dim=1)  # concatenate along channel axis

        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next

    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        return (torch.zeros(batch_size, self.hidden_dim, height, width, device=self.conv.weight.device),
                torch.zeros(batch_size, self.hidden_dim, height, width, device=self.conv.weight.device))


class ConvLSTM(nn.Module):

    """

    Parameters:
        input_dim: Number of channels in input
        hidden_dim: Number of hidden channels
        kernel_size: Size of kernel in convolutions
        num_layers: Number of LSTM layers stacked on each other
        batch_first: Whether or not dimension 0 is the batch or not
        bias: Bias or no bias in Convolution
        return_all_layers: Return the list of computations for all layers
        Note: Will do same padding.

    Input:
        A tensor of size B, T, C, H, W or T, B, C, H, W
    Output:
        A tuple of two lists of length num_layers (or length 1 if return_all_layers is False).
            0 - layer_output_list is the list of lists of length T of each output
            1 - last_state_list is the list of last states
                    each element of the list is a tuple (h, c) for hidden state and memory
    Example:
        >> x = torch.rand((32, 10, 64, 128, 128))
        >> convlstm = ConvLSTM(64, 16, 3, 1, True, True, False)
        >> _, last_states = convlstm(x)
        >> h = last_states[0][0]  # 0 for layer index, 0 for h index
    """

    def __init__(
            self, 
            input_dim, 
            hidden_dim, 
            kernel_size, 
            num_layers,
            batch_first=True, 
            bias=True, 
            return_all_layers=False
        ):
        super(ConvLSTM, self).__init__()

        self._check_kernel_size_consistency(kernel_size)

        # Make sure that both `kernel_size` and `hidden_dim` are lists having len == num_layers
        kernel_size = self._extend_for_multilayer(kernel_size, num_layers)
        hidden_dim = self._extend_for_multilayer(hidden_dim, num_layers)
        if not len(kernel_size) == len(hidden_dim) == num_layers:
            raise ValueError('Inconsistent list length.')

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.bias = bias
        self.return_all_layers = return_all_layers

        cell_list = []
        for i in range(0, self.num_layers):
            cur_input_dim = self.input_dim if i == 0 else self.hidden_dim[i - 1]

            cell_list.append(ConvLSTMCell(input_dim=cur_input_dim,
                                          hidden_dim=self.hidden_dim[i],
                                          kernel_size=self.kernel_size[i],
                                          bias=self.bias))

        self.cell_list = nn.ModuleList(cell_list)

    def forward(self, input_tensor, hidden_state=None):
        """

        Parameters
        ----------
        input_tensor: todo
            5-D Tensor either of shape (t, b, c, h, w) or (b, t, c, h, w)
        hidden_state: todo
            None. todo implement stateful

        Returns
        -------
        last_state_list, layer_output
        """
        if not self.batch_first:
            # (t, b, c, h, w) -> (b, t, c, h, w)
            input_tensor = input_tensor.permute(1, 0, 2, 3, 4)

        b, _, _, h, w = input_tensor.size()

        # Implement stateful ConvLSTM
        if hidden_state is not None:
            raise NotImplementedError()
        else:
            # Since the init is done in forward. Can send image size here
            hidden_state = self._init_hidden(batch_size=b,
                                             image_size=(h, w))

        layer_output_list = []
        last_state_list = []

        seq_len = input_tensor.size(1)
        cur_layer_input = input_tensor

        for layer_idx in range(self.num_layers):

            h, c = hidden_state[layer_idx]
            output_inner = []
            for t in range(seq_len):
                h, c = self.cell_list[layer_idx](input_tensor=cur_layer_input[:, t, :, :, :],
                                                 cur_state=[h, c])
                output_inner.append(h)

            layer_output = torch.stack(output_inner, dim=1)
            cur_layer_input = layer_output

            layer_output_list.append(layer_output)
            last_state_list.append([h, c])

        if not self.return_all_layers:
            layer_output_list = layer_output_list[-1:]
            last_state_list = last_state_list[-1:]

        return layer_output_list, last_state_list

    def _init_hidden(self, batch_size, image_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.cell_list[i].init_hidden(batch_size, image_size))
        return init_states

    @staticmethod
    def _check_kernel_size_consistency(kernel_size):
        if not (isinstance(kernel_size, tuple) or
                (isinstance(kernel_size, list) and all([isinstance(elem, tuple) for elem in kernel_size]))):
            raise ValueError('`kernel_size` must be tuple or list of tuples')

    @staticmethod
    def _extend_for_multilayer(param, num_layers):
        if not isinstance(param, list):
            param = [param] * num_layers
        return param


def spatial_pyramid_pool(previous_conv, num_sample, previous_conv_size, out_pool_size):
    '''
    according to this https://paperswithcode.com/method/spatial-pyramid-pooling
    params:
        previous_conv: a tensor vector of previous convolution layer
        num_sample: an int number of image in the batch
        previous_conv_size: an int vector [height, width] of the matrix features size of previous convolution layer
        out_pool_size: a int vector of expected output size of max pooling layer
        
    returns: a tensor vector with shape [1 x n] is the concentration of multi-level pooling
    '''    
    # print(previous_conv.size())
    for i in range(len(out_pool_size)):
        # print(previous_conv_size)
        h_wid = int(math.ceil(previous_conv_size[0] / out_pool_size[i]))
        w_wid = int(math.ceil(previous_conv_size[1] / out_pool_size[i]))
        h_pad = (h_wid*out_pool_size[i] - previous_conv_size[0] + 1)/2
        w_pad = (w_wid*out_pool_size[i] - previous_conv_size[1] + 1)/2
        maxpool = nn.MaxPool2d((h_wid, w_wid), stride=(h_wid, w_wid), padding=(h_pad, w_pad))
        x = maxpool(previous_conv)
        if(i == 0):
            spp = x.view(num_sample,-1)
            # print("spp size:",spp.size())
        else:
            # print("size:",spp.size())
            spp = torch.cat((spp,x.view(num_sample,-1)), 1)
    return spp

################################################################################################################################################################
### Paper Implementation https://github.com/Justin1904/Low-rank-Multimodal-Fusion/blob/master/model.py ###
################################################################################################################################################################
class HPSConvLSTM3DMultimodal(nn.Module):
    def __init__(
            self, 
            num_classes,
            fusion_method='concat'
        ):
        super(HPSConvLSTM3DMultimodal, self).__init__()

        self.num_classes = num_classes
        self.rank = 10
        self.output_dim = 249
        self.fusion_method = fusion_method
        self.in_channels = 3
        self.out_pool_size = [7, 4, 2, 1]

        self.layer_1 = nn.Sequential(
            Convolution3D(in_planes=self.in_channels, out_planes=64),
            nn.BatchNorm3d(num_features=64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        )

        self.layer_2 = nn.Sequential(
            Convolution3D(in_planes=64, out_planes=128),
            nn.BatchNorm3d(num_features=128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )

        self.layer_3 = nn.Sequential(
            Convolution3D(in_planes=128, out_planes=256),
            Convolution3D(in_planes=256, out_planes=256),
            nn.BatchNorm3d(num_features=256),
            nn.ReLU(inplace=True)
        )

        self.conv_lstm_1 = ConvLSTM(
            input_dim=256,  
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
        
        # Task Specific Layers
        self.fc_rgb = nn.Linear(26880, self.num_classes)
        self.fc_depth = nn.Linear(26880, self.num_classes)

        # Late Multi-Modal Fusion
        self.avg_pool = AverageLayer()
        self.max_pool = MaxLayer()

        self.fc_fusion = nn.Linear(2*num_classes, num_classes)
        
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
    
    def forward(self, inputs):
        #########################################################################################################
        """_______________________________ batch = [rgb_videos, depth_videos] ________________________________"""
        #########################################################################################################
        rgb_video, depth_video = inputs
        rgb_video = self.layer_1(rgb_video)
        depth_video = self.layer_1(depth_video)
        
        rgb_video = self.layer_2(rgb_video)
        depth_video = self.layer_2(depth_video)
        
        rgb_video = self.layer_3(rgb_video)
        depth_video = self.layer_3(depth_video)
        
        rgb_video = rgb_video.permute(0, 2, 1, 3, 4)
        depth_video = depth_video.permute(0, 2, 1, 3, 4)
        
        rgb_video, _ = self.conv_lstm_1(rgb_video)
        depth_video, _ = self.conv_lstm_1(depth_video)
        
        rgb_video = rgb_video[0]
        depth_video = depth_video[0]
        
        _, rgb_last_states = self.conv_lstm_2(rgb_video)
        _, depth_last_states = self.conv_lstm_2(depth_video)
        
        rgb_video = rgb_last_states[0][0]
        depth_video = depth_last_states[0][0]
        
        rgb_video = self.spatial_pyramid_pool(rgb_video)
        depth_video = self.spatial_pyramid_pool(depth_video)

        rgb_video = self.fc_rgb(rgb_video)
        depth_video = self.fc_depth(depth_video)

        if self.fusion_method == 'average':
            videos = [rgb_video, depth_video] 
            fusioned_data = torch.stack(videos, dim=rgb_video.dim())
            outputs = self.avg_pool(fusioned_data)

        elif self.fusion_method == "max":
            videos = [rgb_video, depth_video] 
            fusioned_data = torch.stack(videos, dim=rgb_video.dim())
            outputs = self.max_pool(fusioned_data)
        
        elif self.fusion_method == "concat":
            fusioned_data = torch.cat((rgb_video, depth_video), dim=1)
            outputs = self.fc_fusion(fusioned_data)
            
        elif self.fusion_method == "low_rank":
            print("low_rank")

        return outputs

################################################################################################################################################
        
    # def forward(self, input):
    #     task_to_video_in, task_to_label = {}, {}
    #     for task, (x, y) in input.items():
    #         task_to_video_in[str(task)] = x
    #         task_to_label[str(task)] = y
                
    #     tasks, xs = [], []
    #     for task, x in task_to_video_in.items():
    #         x = self.layer_1(x)
    #         tasks.append(task)
    #         xs.append(x)
    #     task_to_video_1 = dict(zip(tasks, xs))
        
    #     tasks, xs = [], []
    #     for task, x in task_to_video_1.items():
    #         x = self.layer_2(x)
    #         tasks.append(task)
    #         xs.append(x)
    #     task_to_video_2 = dict(zip(tasks, xs))
         
    #     tasks, xs = [], []
    #     for task, x in task_to_video_2.items():
    #         x = self.layer_3(x)
    #         tasks.append(task)
    #         xs.append(x)
    #     task_to_video_3 = dict(zip(tasks, xs))
        
    #     tasks, xs = [], []
    #     for task, x in task_to_video_3.items():
    #         x = x.permute(0, 2, 1, 3, 4)
    #         x, _ = self.conv_lstm_1(x)      
    #         x = x[0]
    #         _, last_states = self.conv_lstm_2(x)
    #         x = last_states[0][0]
    #         x = self.spatial_pyramid_pool(x)
    #         x = self.fc[task](x)
    #         tasks.append(task)
    #         xs.append(x)
                
    #     fusioned_data = torch.stack(xs, dim=xs[0].dim())
    #     fusioned_data = self.avg_pool(fusioned_data)
    #     #fusioned_data = fusioned_data.squeeze(xs[0].dim())
                
    #     return fusioned_data

################################################################################################################################################################
### Paper Implementation https://github.com/Justin1904/Low-rank-Multimodal-Fusion/blob/master/model.py ###
################################################################################################################################################################

# class HPSConvLSTM3DMultimodal(nn.Module):
#     def __init__(
#             self, 
#             task_outputs,
#             rank
#         ):
#         super(HPSConvLSTM3DMultimodal, self).__init__()

#         self.in_channels = 3
#         self.out_pool_size = [7, 4, 2, 1]
#         self.rank = rank

#         self.layer_1 = nn.Sequential(
#             Convolution3D(in_planes=self.in_channels, out_planes=64),
#             nn.BatchNorm3d(num_features=64),
#             nn.ReLU(inplace=True),
#             nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
#         )

#         self.layer_2 = nn.Sequential(
#             Convolution3D(in_planes=64, out_planes=128),
#             nn.BatchNorm3d(num_features=128),
#             nn.ReLU(inplace=True),
#             nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
#         )

#         self.layer_3 = nn.Sequential(
#             Convolution3D(in_planes=128, out_planes=256),
#             Convolution3D(in_planes=256, out_planes=256),
#             nn.BatchNorm3d(num_features=256),
#             nn.ReLU(inplace=True)
#         )

#         self.conv_lstm_1 = ConvLSTM(
#             input_dim=256,  
#             hidden_dim=256,  
#             kernel_size=(3,3),  
#             num_layers=1 
#         )

#         self.conv_lstm_2 = ConvLSTM(
#             input_dim=256,  
#             hidden_dim=384, 
#             kernel_size=(3,3),  
#             num_layers=1  
#         )
        
#         fc_layers_per_tasks = []
#         for task_id, task_classes in task_outputs.items():
#             fc_task_i = nn.Linear(26880, task_classes)
#             fc_layers_per_tasks.append([str(task_id), fc_task_i])        
#         self.fc = nn.ModuleDict(fc_layers_per_tasks)

#         # Late Multi-Modal Fusion
#         self.audio_factor = Parameter(torch.Tensor(self.rank, self.audio_hidden + 1, self.output_dim))
#         self.video_factor = Parameter(torch.Tensor(self.rank, self.video_hidden + 1, self.output_dim))
#         self.text_factor = Parameter(torch.Tensor(self.rank, self.text_out + 1, self.output_dim))
#         self.fusion_weights = Parameter(torch.Tensor(1, self.rank))
#         self.fusion_bias = Parameter(torch.Tensor(1, self.output_dim))

#     def spatial_pyramid_pool(self, previous_conv):
#         batch_size, num_channels, previous_conv_height, previous_conv_width = previous_conv.size()

#         out_pool = []
#         for size in self.out_pool_size:
#             h_wid = int(math.ceil(previous_conv_height / size))
#             w_wid = int(math.ceil(previous_conv_width / size))
#             h_pad = (h_wid * size - previous_conv_height + 1) // 2
#             w_pad = (w_wid * size - previous_conv_width + 1) // 2
#             maxpool = nn.MaxPool2d((h_wid, w_wid), stride=(h_wid, w_wid), padding=(h_pad, w_pad))
#             x = maxpool(previous_conv)
#             spp = x.view(batch_size, -1)
#             out_pool.append(spp)

#         return torch.cat(out_pool, dim=1)
    
#     def forward(self, input):
#         task_to_video_in, task_to_label = {}, {}
#         for task, (x, y) in input.items():
#             task_to_video_in[str(task)] = x
#             task_to_label[str(task)] = y
                
#         tasks, xs = [], []
#         for task, x in task_to_video_in.items():
#             x = self.layer_1(x)
#             tasks.append(task)
#             xs.append(x)
#         task_to_video_1 = dict(zip(tasks, xs))
        
#         tasks, xs = [], []
#         for task, x in task_to_video_1.items():
#             x = self.layer_2(x)
#             tasks.append(task)
#             xs.append(x)
#         task_to_video_2 = dict(zip(tasks, xs))
         
#         tasks, xs = [], []
#         for task, x in task_to_video_2.items():
#             x = self.layer_3(x)
#             tasks.append(task)
#             xs.append(x)
#         task_to_video_3 = dict(zip(tasks, xs))
        
#         tasks, xs = [], []
#         for task, x in task_to_video_3.items():
#             x = x.permute(0, 2, 1, 3, 4)
#             x, _ = self.conv_lstm_1(x)      
#             x = x[0]
#             _, last_states = self.conv_lstm_2(x)
#             x = last_states[0][0]
#             x = self.spatial_pyramid_pool(x)
#             x = self.fc[task](x)
#             tasks.append(task)
#             xs.append(x)
#         task_to_video_out = dict(zip(tasks, xs))
        
#         if xs[0].is_cuda:
#             DTYPE = torch.cuda.FloatTensor
#         else:
#             DTYPE = torch.FloatTensor

#         batch_size = xs[0].size(0)
#         tasks, xs = [], []
#         for task, x in task_to_video_3.items():
#             x = torch.cat((Variable(torch.ones(batch_size, 1).type(DTYPE), requires_grad=False), x), dim=1)
            
#             tasks.append(task)
#             xs.append(x)
#         _audio_h = torch.cat((Variable(torch.ones(batch_size, 1).type(DTYPE), requires_grad=False), audio_h), dim=1)
#         _video_h = torch.cat((Variable(torch.ones(batch_size, 1).type(DTYPE), requires_grad=False), video_h), dim=1)
#         _text_h = torch.cat((Variable(torch.ones(batch_size, 1).type(DTYPE), requires_grad=False), text_h), dim=1)

        
#         fusion_audio = torch.matmul(_audio_h, self.audio_factor)
#         fusion_video = torch.matmul(_video_h, self.video_factor)
#         fusion_text = torch.matmul(_text_h, self.text_factor)
#         fusion_zy = fusion_audio * fusion_video * fusion_text

#         # output = torch.sum(fusion_zy, dim=0).squeeze()
#         # use linear transformation instead of simple summation, more flexibility
#         output = torch.matmul(self.fusion_weights, fusion_zy.permute(1, 0, 2)).squeeze() + self.fusion_bias
#         output = output.view(-1, self.output_dim)

#         output = {}
#         for task, x in task_to_video_out.items():
#             y = task_to_label[task]
#             output[int(task)] = (x, y)
#         return output

################################################################################################################################################################
### Github Implementation ###
################################################################################################################################################################
# class HPSConvLSTM3DMultimodal(nn.Module):
#     def __init__(
#             self, 
#             task_outputs
#         ):
#         super(HPSConvLSTM3DMultimodal, self).__init__()

#         self.in_channels = 3
#         self.out_pool_size = [7, 4, 2, 1]

#         self.layer_1 = nn.Sequential(
#             Convolution3D(in_planes=self.in_channels, out_planes=64),
#             nn.BatchNorm3d(num_features=64),
#             nn.ReLU(inplace=True),
#             nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
#         )

#         self.layer_2 = nn.Sequential(
#             Convolution3D(in_planes=64, out_planes=128),
#             nn.BatchNorm3d(num_features=128),
#             nn.ReLU(inplace=True),
#             nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
#         )

#         self.layer_3 = nn.Sequential(
#             Convolution3D(in_planes=128, out_planes=256),
#             Convolution3D(in_planes=256, out_planes=256),
#             nn.BatchNorm3d(num_features=256),
#             nn.ReLU(inplace=True)
#         )

#         self.conv_lstm_1 = ConvLSTM(
#             input_dim=256,  
#             hidden_dim=256,  
#             kernel_size=(3,3),  
#             num_layers=1 
#         )

#         self.conv_lstm_2 = ConvLSTM(
#             input_dim=256,  
#             hidden_dim=384, 
#             kernel_size=(3,3),  
#             num_layers=1  
#         )
        
#         fc_layers_per_tasks = []
#         for task_id, task_classes in task_outputs.items():
#             fc_task_i = nn.Linear(26880, task_classes)
#             fc_layers_per_tasks.append([str(task_id), fc_task_i])        
#         self.fc = nn.ModuleDict(fc_layers_per_tasks)

#         # Late Multi-Modal Fusion
#         self.late_fusion = nn.Sequential(
#             nn.Linear(26880, 1024),
#             nn.ReLU(inplace=True),
#             nn.Linear(1024, 512),
#             nn.ReLU(inplace=True),
#             nn.Linear(512, 256),
#             nn.ReLU(inplace=True)
#         )

#     def spatial_pyramid_pool(self, previous_conv):
#         batch_size, num_channels, previous_conv_height, previous_conv_width = previous_conv.size()

#         out_pool = []
#         for size in self.out_pool_size:
#             h_wid = int(math.ceil(previous_conv_height / size))
#             w_wid = int(math.ceil(previous_conv_width / size))
#             h_pad = (h_wid * size - previous_conv_height + 1) // 2
#             w_pad = (w_wid * size - previous_conv_width + 1) // 2
#             maxpool = nn.MaxPool2d((h_wid, w_wid), stride=(h_wid, w_wid), padding=(h_pad, w_pad))
#             x = maxpool(previous_conv)
#             spp = x.view(batch_size, -1)
#             out_pool.append(spp)

#         return torch.cat(out_pool, dim=1)
    
#     def forward(self, input):
#         task_to_video_in, task_to_label = {}, {}
#         for task, (x, y) in input.items():
#             task_to_video_in[str(task)] = x
#             task_to_label[str(task)] = y
                
#         tasks, xs = [], []
#         for task, x in task_to_video_in.items():
#             x = self.layer_1(x)
#             tasks.append(task)
#             xs.append(x)
#         task_to_video_1 = dict(zip(tasks, xs))
        
#         tasks, xs = [], []
#         for task, x in task_to_video_1.items():
#             x = self.layer_2(x)
#             tasks.append(task)
#             xs.append(x)
#         task_to_video_2 = dict(zip(tasks, xs))
         
#         tasks, xs = [], []
#         for task, x in task_to_video_2.items():
#             x = self.layer_3(x)
#             tasks.append(task)
#             xs.append(x)
#         task_to_video_3 = dict(zip(tasks, xs))
        
#         tasks, xs = [], []
#         for task, x in task_to_video_3.items():
#             x = x.permute(0, 2, 1, 3, 4)
#             x, _ = self.conv_lstm_1(x)      
#             x = x[0]
#             _, last_states = self.conv_lstm_2(x)
#             x = last_states[0][0]
#             x = self.spatial_pyramid_pool(x)
#             x = self.fc[task](x)
#             tasks.append(task)
#             xs.append(x)
#         task_to_video_out = dict(zip(tasks, xs))
        
#         # Late Multi-Modal Fusion
#         tasks, xs = [], []
#         for task, x in task_to_video_out.items():
#             x = self.late_fusion(x)
#             tasks.append(task)
#             xs.append(x)
#         task_to_video_out = dict(zip(tasks, xs))

#         output = {}
#         for task, x in task_to_video_out.items():
#             y = task_to_label[task]
#             output[int(task)] = (x, y)
#         return output