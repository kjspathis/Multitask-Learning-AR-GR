import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.parameter import Parameter
from torch.nn.init import xavier_normal
from typing import Union, Tuple


################################################################################################################################################################
###                                                                        UTILS                                                                             ###
################################################################################################################################################################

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
        super(Convolution3D, self).__init__(
            in_channels=in_planes, 
            out_channels=out_planes,
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            bias=bias    
        )

################################################################################################################################################################
###                                                            CROSS STITCH UNITS                                                                            ###
################################################################################################################################################################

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
        # out = {}
        # for t_i in task_features.keys():
        #     prod = torch.stack([self.cross_stitch_unit[str(t_i)][str(t_j)](task_features[str(t_j)]) for t_j in task_features.keys()])
        #     out[str(t_i)] = torch.sum(prod, dim=0)
        out = {}
        for t_i in task_features.keys():
            prods = []
            for t_j in task_features.keys():
                prods.append(self.cross_stitch_unit[t_i][t_j](task_features[t_j]))
            out[t_i] = torch.sum(torch.stack(prods), dim=0)
        return out

################################################################################################################################################################
###                                                               CONVLSTM COMPONENTS                                                                        ###
################################################################################################################################################################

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

################################################################################################################################################################
###                                                         CrossStitchConvLSTM3DMultimodal                                                                  ###
################################################################################################################################################################

#TODO: DATE: 0109 Not done Im not sure how to handle multitask and multimodal in the same class
class CrossStitchConvLSTM3DMultimodal(nn.Module):
    def __init__(
            self, 
            num_classes,
            alpha_same, 
            alpha_diff,
            fusion_method='concat'
        ):
        super(CrossStitchConvLSTM3DMultimodal, self).__init__()

        self.num_classes = num_classes
        self.rank = 10
        self.output_dim = 249
        self.fusion_method = fusion_method

        self.in_channels = 3
        self.out_pool_size = [7, 4, 2, 1]
        self.modalities_as_tasks = ['rgb','depth']

        layer_1_per_tasks = []
        for task_id in self.modalities_as_tasks:
            layer_1_task_i = nn.Sequential(
                Convolution3D(in_planes=self.in_channels, out_planes=64),
                nn.BatchNorm3d(num_features=64),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
            )
            layer_1_per_tasks.append([task_id, layer_1_task_i])
        self.layer_1 = nn.ModuleDict(layer_1_per_tasks)

        self.cross_stich_1 = CrossStitchUnit(
            tasks=2, 
            num_channels=64, 
            alpha_same=alpha_same, 
            alpha_diff=alpha_diff
        )

        layer_2_per_tasks = []
        for task_id in self.modalities_as_tasks:
            layer_2_task_i = nn.Sequential(
                Convolution3D(in_planes=64, out_planes=128),
                nn.BatchNorm3d(num_features=128),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
            )
            layer_2_per_tasks.append([task_id, layer_2_task_i])
        self.layer_2 = nn.ModuleDict(layer_2_per_tasks)

        self.cross_stich_2 = CrossStitchUnit(
            tasks=2, 
            num_channels=128, 
            alpha_same=alpha_same, 
            alpha_diff=alpha_diff
        )

        layer_3_per_tasks = []
        for task_id in self.modalities_as_tasks:
            layer_3_task_i = nn.Sequential(
                Convolution3D(in_planes=128, out_planes=256),
                Convolution3D(in_planes=256, out_planes=256),
                nn.BatchNorm3d(num_features=256),
                nn.ReLU(inplace=True)
            )
            layer_3_per_tasks.append([task_id, layer_3_task_i])
        self.layer_3 = nn.ModuleDict(layer_3_per_tasks)

        self.cross_stich_3 = CrossStitchUnit(
            tasks=2, 
            num_channels=256, 
            alpha_same=alpha_same, 
            alpha_diff=alpha_diff
        )

        conv_lstm_1_per_tasks = []
        for task_id in self.modalities_as_tasks:
            conv_lstm_1_task_i = ConvLSTM(
                input_dim=256,  
                hidden_dim=256,  
                kernel_size=(3,3),  
                num_layers=1  
            )
            conv_lstm_1_per_tasks.append([task_id, conv_lstm_1_task_i]) 
        self.conv_lstm_1 = nn.ModuleDict(conv_lstm_1_per_tasks)

        conv_lstm_2_per_tasks = []
        for task_id in self.modalities_as_tasks:
            conv_lstm_2_task_i = ConvLSTM(
                input_dim=256,  
                hidden_dim=384,  
                kernel_size=(3,3),  
                num_layers=1  
            )
            conv_lstm_2_per_tasks.append([task_id, conv_lstm_2_task_i])
        self.conv_lstm_2 = nn.ModuleDict(conv_lstm_2_per_tasks)
        
        fc_layers_per_tasks = []
        for task_id in self.modalities_as_tasks:
            fc_task_i = nn.Linear(26880, num_classes)
            fc_layers_per_tasks.append([task_id, fc_task_i])        
        self.fc = nn.ModuleDict(fc_layers_per_tasks)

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

        task_to_video_in_rgb = {'rgb':rgb_video, 'depth':rgb_video}
        task_to_video_in_depth = {'rgb':depth_video, 'depth':depth_video}
        
        # tasks, xs = [], []
        # for task, x in task_to_video_in.items():
        #     x = self.layer_1[task](x)
        #     tasks.append(task)
        #     xs.append(x)
        # task_to_video_1 = dict(zip(tasks, xs))

        # task_to_video_1_cs = self.cross_stich_1(task_to_video_1)
        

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