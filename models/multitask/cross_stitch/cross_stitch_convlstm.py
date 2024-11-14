import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Optional, Tuple, Union

# Authors: Simon Vandenhende
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)
class ChannelWiseMultiply(nn.Module):
    def __init__(self, num_channels):
        super(ChannelWiseMultiply, self).__init__()
        self.param = nn.Parameter(torch.FloatTensor(num_channels), requires_grad=True)

    def init_value(self, value):
        with torch.no_grad():
            self.param.data.fill_(value)

    def forward(self, x):
        return torch.mul(input=self.param.view(1, -1, 1, 1, 1), other=x)

class CrossStitchUnit(nn.Module):
    def __init__(
            self, 
            tasks, 
            num_channels, 
            alpha_same, 
            alpha_diff
        ):
        super(CrossStitchUnit, self).__init__()
        
        self.cross_stitch_unit = nn.ModuleDict({str(t): nn.ModuleDict({str(t): ChannelWiseMultiply(num_channels) for t in range(tasks)}) for t in range(tasks)})
        
        for t_i in range(tasks):
            for t_j in range(tasks):
                if t_i == t_j:
                    self.cross_stitch_unit[str(t_i)][str(t_j)].init_value(alpha_same)
                else:
                    self.cross_stitch_unit[str(t_i)][str(t_j)].init_value(alpha_diff)

    def forward(self, task_features):
        out = {}
        for t_i in task_features.keys():
            prods = []
            for t_j in task_features.keys():
                prods.append(self.cross_stitch_unit[t_i][t_j](task_features[t_j]))
            out[t_i] = torch.sum(torch.stack(prods), dim=0)
        return out

##############################################################################################################
# Authors: Konstantinos Spathis
# Licensed under NTUA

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

class ConvLSTMCell(nn.Module):

    def __init__(self, input_dim, hidden_dim, kernel_size, bias):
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
        if not self.batch_first:
            input_tensor = input_tensor.permute(1, 0, 2, 3, 4)

        b, _, _, h, w = input_tensor.size()

        if hidden_state is not None:
            raise NotImplementedError()
        else:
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

class CrossStitchConvLSTM3DModel(nn.Module):
    def __init__(
            self, 
            task_outputs,
            alpha_same, 
            alpha_diff
        ):
        super(CrossStitchConvLSTM3DModel, self).__init__()

        self.task_outputs = task_outputs
        self.num_tasks = len(list(task_outputs.keys()))

        self.in_channels = 3
        self.out_pool_size = [7, 4, 2, 1]

        layer_1_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_1_task_i = nn.Sequential(
                Convolution3D(in_planes=self.in_channels, out_planes=64),
                nn.BatchNorm3d(num_features=64),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
            )
            layer_1_per_tasks.append([str(task_id), layer_1_task_i])
        self.layer_1 = nn.ModuleDict(layer_1_per_tasks)

        self.cross_stich_1 = CrossStitchUnit(self.num_tasks, 64, alpha_same, alpha_diff)

        layer_2_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_2_task_i = nn.Sequential(
                Convolution3D(in_planes=64, out_planes=128),
                nn.BatchNorm3d(num_features=128),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
            )
            layer_2_per_tasks.append([str(task_id), layer_2_task_i])
        self.layer_2 = nn.ModuleDict(layer_2_per_tasks)

        self.cross_stich_2 = CrossStitchUnit(self.num_tasks, 128, alpha_same, alpha_diff)

        layer_3_per_tasks = []
        for task_id, _ in task_outputs.items():
            layer_3_task_i = nn.Sequential(
                Convolution3D(in_planes=128, out_planes=256),
                Convolution3D(in_planes=256, out_planes=256),
                nn.BatchNorm3d(num_features=256),
                nn.ReLU(inplace=True)
            )
            layer_3_per_tasks.append([str(task_id), layer_3_task_i])
        self.layer_3 = nn.ModuleDict(layer_3_per_tasks)

        self.cross_stich_3 = CrossStitchUnit(self.num_tasks, 256, alpha_same, alpha_diff)

        conv_lstm_1_per_tasks = []
        for task_id, _ in task_outputs.items():
            conv_lstm_1_task_i = ConvLSTM(
                input_dim=256,  
                hidden_dim=256,  
                kernel_size=(3,3),  
                num_layers=1  
            )
            conv_lstm_1_per_tasks.append([str(task_id), conv_lstm_1_task_i]) 
        self.conv_lstm_1 = nn.ModuleDict(conv_lstm_1_per_tasks)

        conv_lstm_2_per_tasks = []
        for task_id, _ in task_outputs.items():
            conv_lstm_2_task_i = ConvLSTM(
                input_dim=256,  
                hidden_dim=384,  
                kernel_size=(3,3),  
                num_layers=1  
            )
            conv_lstm_2_per_tasks.append([str(task_id), conv_lstm_2_task_i])
        self.conv_lstm_2 = nn.ModuleDict(conv_lstm_2_per_tasks)
        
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
    
    def forward(self, inputs):
        
        # Option 1 : inputs : x, task = input
        x, x_task = inputs
        task_to_video_in = {}
        for task_id in range(self.num_tasks):
            task_to_video_in[str(task_id)] = x

        # Option 2 : inputs : {task_id: (x, y)} for task_id in range(num_tasks)
        # task_to_video_in, task_to_label = {}, {}
        # for task, (x, y) in inputs.items():
        #     task_to_video_in[str(task)] = x
        #     task_to_label[str(task)] = y
                        
        tasks, xs = [], []
        for task, x in task_to_video_in.items():
            x = self.layer_1[task](x)
            tasks.append(task)
            xs.append(x)
        task_to_video_1 = dict(zip(tasks, xs))

        task_to_video_1_cs = self.cross_stich_1(task_to_video_1)
        
        tasks, xs = [], []
        for task, x in task_to_video_1_cs.items():
            x = self.layer_2[task](x)
            tasks.append(task)
            xs.append(x)
        task_to_video_2 = dict(zip(tasks, xs))
                
        task_to_video_2_cs = self.cross_stich_2(task_to_video_2)
        
        tasks, xs = [], []
        for task, x in task_to_video_2_cs.items():
            x = self.layer_3[task](x)
            tasks.append(task)
            xs.append(x)
        task_to_video_3 = dict(zip(tasks, xs))
        
        task_to_video_3_cs = self.cross_stich_3(task_to_video_3)           

        # Option 1 : inputs : x, task = input
        video_out = task_to_video_3_cs[str(x_task)]
        video_out = video_out.permute(0, 2, 1, 3, 4)
        video_out, _ = self.conv_lstm_1[str(x_task)](video_out)      
        video_out = video_out[0]
        _, last_states = self.conv_lstm_2[str(x_task)](video_out)
        video_out = last_states[0][0]
        video_out = self.spatial_pyramid_pool(video_out)
        video_out = self.fc[str(x_task)](video_out)
        outputs = (video_out, x_task)

        # Option 2 : inputs : {task_id: (x, y)} for task_id in range(num_tasks)
        # tasks, xs = [], []
        # for task, x in task_to_video_3_cs.items():
        #     x = x.permute(0, 2, 1, 3, 4)
        #     x, _ = self.conv_lstm_1[task](x)      
        #     x = x[0]
        #     _, last_states = self.conv_lstm_2[task](x)
        #     x = last_states[0][0]
        #     x = self.spatial_pyramid_pool(x)
        #     x = self.fc[task](x)
        #     tasks.append(task)
        #     xs.append(x)
        # task_to_video_out = dict(zip(tasks, xs))
        
        # outputs = {}
        # for task, x in task_to_video_out.items():
        #     y = task_to_label[task]
        #     outputs[int(task)] = (x, y)
        
        return outputs