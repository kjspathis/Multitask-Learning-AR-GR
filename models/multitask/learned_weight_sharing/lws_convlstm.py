import math
import torch
import torch.nn as nn
from typing import Union, Tuple

from dataloaders.multitask.task_routing import IgnoreTaskRouting, StaticTaskRouting, LearnedTaskRouting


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

class ConvLSTM3DMultitaskLWS(nn.Module):
    def __init__(
            self, 
            task_outputs, 
            num_modules
        ):
        super(ConvLSTM3DMultitaskLWS, self).__init__()

        self.in_channels = 3
        self.num_tasks = len(list(task_outputs.keys()))
        self.out_pool_size = [7, 4, 2, 1]

        layer_1_modules = [nn.Sequential(
            Convolution3D(in_planes=self.in_channels, out_planes=64),
            nn.BatchNorm3d(num_features=64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        ) for _ in range(num_modules)]
        self.layer_1 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_1_modules)

        layer_2_modules = [nn.Sequential(
            Convolution3D(in_planes=64, out_planes=128),
            nn.BatchNorm3d(num_features=128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        ) for _ in range(num_modules)]
        self.layer_2 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_2_modules)
        
        layer_3_modules = [nn.Sequential(
            Convolution3D(in_planes=128, out_planes=256),
            Convolution3D(in_planes=256, out_planes=256),
            nn.BatchNorm3d(num_features=256),
            nn.ReLU(inplace=True)
        ) for _ in range(num_modules)]
        self.layer_3 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=layer_3_modules)

        conv_lstm_1_modules = [ConvLSTM(
            input_dim=256,  
            hidden_dim=256,  
            kernel_size=(3,3),  
            num_layers=1 
        ) for _ in range(num_modules)]
        self.conv_lstm_1 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=conv_lstm_1_modules)
        
        conv_lstm_2_modules = [ConvLSTM(
            input_dim=256,  
            hidden_dim=384,  
            kernel_size=(3,3),  
            num_layers=1  
        ) for _ in range(num_modules)]
        self.conv_lstm_2 = LearnedTaskRouting(num_tasks=self.num_tasks, module_list=conv_lstm_2_modules)

        #self.fc = nn.Linear(26880, num_classes)
        #self.fc = StaticTaskRouting(self.num_tasks, [nn.Linear(512 * block.expansion, task_classes) for task_classes in task_outputs])
        self.fc = StaticTaskRouting(self.num_tasks, [nn.Linear(26880, task_classes) for _, task_classes in task_outputs.items()])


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
        
        x = self.layer_1(x)            # Conv1 shape: torch.Size([bs, 64, 32, 112, 112])
        x = self.layer_2(x)            # Conv2 shape: torch.Size([bs, 128, 32, 56, 56])
        x = self.layer_3(x)            # Conv3 shape: torch.Size([bs, 256, 32, 28, 28])

        x = (x[0].permute(0, 2, 1, 3, 4), x[1])
        
        convlstm_1_out = self.conv_lstm_1(x)      
        x = (convlstm_1_out[0][0], convlstm_1_out[1])
        x = (x[0][0], x[1])
        
        convlstm_2_out = self.conv_lstm_2(x)
        x = (convlstm_2_out[0][1], convlstm_2_out[1])
        x = (x[0][0][0], x[1])
        
        # Spatial Pyramid Pooling
        x = (self.spatial_pyramid_pool(x[0]), x[1])

        x = self.fc(x)

        return x

# class ConvLSTM3DMultitaskFull(nn.Module):
#     def __init__(
#             self, 
#             task_outputs
#         ):
#         super(ConvLSTM3DMultitaskFull, self).__init__()

#         self.task_outputs = task_outputs
#         self.num_tasks = len(task_outputs)

#         self.in_channels = 3
#         self.out_pool_size = [7, 4, 2, 1]

#         self.layer_1 = IgnoreTaskRouting(
#             nn.Sequential(
#                 Convolution3D(in_planes=self.in_channels, out_planes=64),
#                 nn.BatchNorm3d(num_features=64),
#                 nn.ReLU(inplace=True),
#                 nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
#             )
#         )

#         self.layer_2 = IgnoreTaskRouting(
#             nn.Sequential(
#                 Convolution3D(in_planes=64, out_planes=128),
#                 nn.BatchNorm3d(num_features=128),
#                 nn.ReLU(inplace=True),
#                 nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
#             )
#         )

#         self.layer_3 = IgnoreTaskRouting(
#             nn.Sequential(
#                 Convolution3D(in_planes=128, out_planes=256),
#                 Convolution3D(in_planes=256, out_planes=256),
#                 nn.BatchNorm3d(num_features=256),
#                 nn.ReLU(inplace=True)
#             )
#         )
        
#         # ConvLSTM layers
#         lstm_input_dim = 256  # Input dimension from the previous ConvLSTM layer
#         self.conv_lstm_1 = IgnoreTaskRouting(
#             ConvLSTM(
#                 input_dim=lstm_input_dim,  # Use the previously defined input dimension (256)
#                 hidden_dim=256,  # First ConvLSTM layer with 256 hidden channels
#                 kernel_size=(3,3),  # Convolutional kernel size is 3x3x3 with stride 1x1
#                 num_layers=1  # Only one layer for the first ConvLSTM
#             )
#         )

#         self.conv_lstm_2 = IgnoreTaskRouting(
#             ConvLSTM(
#                 input_dim=256,  # Input dimension from the previous ConvLSTM layer
#                 hidden_dim=384,  # Second ConvLSTM layer with 384 hidden channels
#                 kernel_size=(3,3),  # Convolutional kernel size is 3x3x3 with stride 1x1
#                 num_layers=1  # Only one layer for the second ConvLSTM
#             )
#         )

#         # self.spatial_pyramid_pool_layer = IgnoreTaskRouting(
#         #     nn.Sequential(
#         #         nn.AdaptiveAvgPool3d((1, 1, 1)),
#         #         Flatten()
#         #     )
#         # )

#         #self.fc = nn.Linear(26880, num_classes)
#         #self.fc = StaticTaskRouting(self.num_tasks, [nn.Linear(512 * block.expansion, task_classes) for task_classes in task_outputs])
#         self.fc = StaticTaskRouting(self.num_tasks, [nn.Linear(26880, task_classes) for _, task_classes in task_outputs.items()])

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
    
#     def forward(self, x):
        
#         x = self.layer_1(x)            # Conv1 shape: torch.Size([bs, 64, 32, 112, 112])
#         x = self.layer_2(x)            # Conv2 shape: torch.Size([bs, 128, 32, 56, 56])
#         x = self.layer_3(x)            # Conv3 shape: torch.Size([bs, 256, 32, 28, 28])

#         x = (x[0].permute(0, 2, 1, 3, 4), x[1])
        
#         convlstm_1_out = self.conv_lstm_1(x)      
#         x = (convlstm_1_out[0][0], convlstm_1_out[1])
#         x = (x[0][0], x[1])
        
#         convlstm_2_out = self.conv_lstm_2(x)
#         x = (convlstm_2_out[0][1], convlstm_2_out[1])
#         x = (x[0][0][0], x[1])

#         # Spatial Pyramid Pooling
#         x = (self.spatial_pyramid_pool(x[0]), x[1])

#         x = self.fc(x)

#         return x