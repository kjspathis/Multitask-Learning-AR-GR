from typing import Tuple

import torch
from torch import nn

#################################################################################################################################################################
###                     Soft Parameter Sharing according to https://avivnavon.github.io/blog/parameter-sharing-in-deep-learning/                    ### start ###
#################################################################################################################################################################

# """Soft parameter sharing via l_2 regularization
# """


# class FFNN(nn.Module):
#     """Simple FF network with multiple outputs.
#     """
#     def __init__(
#         self,
#         input_size,
#         hidden_size,
#         n_hidden,
#         n_outputs,
#         dropout_rate=.1,
#     ):
#         """
#         :param input_size: input size
#         :param hidden_size: common hidden size for all layers
#         :param n_hidden: number of hidden layers
#         :param n_outputs: number of outputs
#         :param dropout_rate: dropout rate
#         """
#         super().__init__()
#         assert 0 <= dropout_rate < 1
#         self.input_size = input_size

#         h_sizes = [self.input_size] + [hidden_size for _ in range(n_hidden)] + [n_outputs]

#         self.hidden = nn.ModuleList()
#         for k in range(len(h_sizes) - 1):
#             self.hidden.append(
#                 nn.Linear(
#                     h_sizes[k],
#                     h_sizes[k + 1]
#                 )
#             )

#         self.relu = nn.ReLU()
#         self.dropout = nn.Dropout(p=dropout_rate)

#     def forward(self, x):

#         for layer in self.hidden[:-1]:
#             x = layer(x)
#             x = self.relu(x)
#             x = self.dropout(x)

#         return self.hidden[-1](x)


# class TaskIndependentNets(nn.Module):
#     """Independent FFNN for each task
#     """

#     def __init__(
#             self,
#             input_size,
#             hidden_size,
#             n_hidden,
#             n_outputs,
#             dropout_rate=.1,
#     ):

#         super().__init__()

#         self.n_outputs = n_outputs
#         self.task_nets = nn.ModuleList()
#         for _ in range(n_outputs):
#             self.task_nets.append(
#                 FFNN(
#                     input_size=input_size,
#                     hidden_size=hidden_size,
#                     n_hidden=n_hidden,
#                     n_outputs=1,
#                     dropout_rate=dropout_rate,
#                 )
#             )

#     def forward(self, x):
 
#         return torch.cat(
#             tuple(task_model(x) for task_model in self.task_nets),
#             dim=1
#         )


# class SoftSharing(nn.Module):
#     """FFNN with soft parameter sharing via 
# l
# 2
#  regularization
#     """

#     def __init__(
#         self,
#         input_size,
#         hidden_size,
#         n_hidden,
#         dropout_rate=.1,
#     ):

#         super().__init__()

#         self.model = TaskIndependentNets(
#             input_size=input_size,
#             hidden_size=hidden_size,
#             n_hidden=n_hidden,
#             n_outputs=2,  # we assume we have two tasks. For more tasks, 
#                           # we must change the soft penalty structure
#             dropout_rate=dropout_rate
#         )
        
#     def get_param_groups(self):
#         """
#         :return: returns a list of lists of related params from all tasks specific networks
#         """
#         param_groups = []
#         for out in zip(*[n.named_parameters() for n in self.model.task_nets]):
#             if 'weight' in out[0][0]:
#                 param_groups.append(
#                     [
#                         out[i][1]
#                         for i in range(len(out))
#                     ]
#                 )
#         return param_groups

#     def soft_loss(self):
#         param_groups = self.get_param_groups()

#         soft_sharing_loss = torch.tensor(0.)
#         for params in param_groups:
#             soft_sharing_loss += torch.norm(params[0] - params[1], p='fro')

#         return soft_sharing_loss

#     def forward(self, x, return_loss=False) -> Tuple:
#         """
#         :param x: input
#         :param return_loss: If True, soft sharing loss will be returned
#         :return: always returns a tuple.
#         """
#         outupts = tuple([self.model(x)], )

#         if return_loss:
#             soft_loss = self.soft_loss()
#             outupts = outupts + (soft_loss, )

#         return outupts

#################################################################################################################################################################
###                     Soft Parameter Sharing according to https://avivnavon.github.io/blog/parameter-sharing-in-deep-learning/                      ### end ###
#################################################################################################################################################################

#################################################################################################################################################################
###                          Soft Parameter Sharing according to https://github.com/lolemacs/soft-sharing/tree/master                               ### start ###
#################################################################################################################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init

class SConv3d(nn.Module):
    def __init__(
            self, 
            bank, 
            stride=1, 
            padding=1
        ):
        super(SConv3d, self).__init__()
        self.stride = stride
        self.padding = padding
        self.bank = bank
        self.coefficients = nn.Parameter(torch.zeros(bank.coefficient_shape))

    def forward(self, input):
        params = self.bank(self.coefficients)
        return F.conv3d(input, params, stride=self.stride, padding=self.padding)
    
class TemplateBank(nn.Module):
    def __init__(
            self, 
            num_templates, 
            in_planes, 
            out_planes, 
            kernel_size
        ):
        super(TemplateBank, self).__init__()
        self.coefficient_shape = (num_templates,1,1,1,1)
        templates = []
        for _ in range(num_templates):
            templates_helper = torch.Tensor(out_planes, in_planes, kernel_size, kernel_size)
            templates.append(templates_helper)
        for i in range(num_templates): 
            init.kaiming_normal_(templates[i])
        self.templates = nn.Parameter(torch.stack(templates))

    def forward(self, coefficients):
        return (self.templates*coefficients).sum(0)

class SConv2d(nn.Module):
    def __init__(
            self, 
            bank, 
            stride=1, 
            padding=1
        ):
        super(SConv2d, self).__init__()
        self.stride = stride
        self.padding = padding
        self.bank = bank
        self.coefficients = nn.Parameter(torch.zeros(bank.coefficient_shape))

    def forward(self, input):
        params = self.bank(self.coefficients)
        return F.conv2d(input, params, stride=self.stride, padding=self.padding)

class CNN(nn.Module):
  def __init__(self):
    super(CNN, self).__init__()
    self.conv1 = nn.Conv2d(1, 10, kernel_size=3, stride=1, padding=0)
    
    self.conv2 = nn.Conv2d(10, 10, kernel_size=3, stride=1, padding=1)
    self.conv3 = nn.Conv2d(10, 10, kernel_size=3, stride=1, padding=1)
    self.conv4 = nn.Conv2d(10, 10, kernel_size=3, stride=1, padding=1)
    
  def forward(self, x):
    x = F.relu(self.conv1(x))
    x = F.relu(self.conv2(x))
    x = F.relu(self.conv3(x))
    x = F.relu(self.conv4(x))
    return x

class CNN2(nn.Module):
  def __init__(self):
    super(CNN, self).__init__()
    self.conv1 = nn.Conv2d(1, 10, kernel_size=3, stride=1, padding=0)
    
    self.bank = TemplateBank(num_templates=3, in_planes=10, out_planes=10, kernel_size=3)
    self.conv2 = SConv2d(bank=self.bank, stride=1, padding=1)
    self.conv3 = SConv2d(bank=self.bank, stride=1, padding=1)
    self.conv4 = SConv2d(bank=self.bank, stride=1, padding=1)
    
  def forward(self, x):
    x = F.relu(self.conv1(x))
    x = F.relu(self.conv2(x))
    x = F.relu(self.conv3(x))
    x = F.relu(self.conv4(x))
    return x

#################################################################################################################################################################
###                          Soft Parameter Sharing according to https://github.com/lolemacs/soft-sharing/tree/master                                 ### end ###
#################################################################################################################################################################

#################################################################################################################################################################
###                                                      Custom Soft Parameter Sharing                                                              ### start ###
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
class SoftParameterSharingMTLModel(nn.Module):
    def __init__(
            self,
            model,
            input_size,
            task_outputs
        ) -> None:
        super().__init__()
        
        replace_module_with_identity(model=model, module_old_type=nn.Linear, module_new_type=Identity())
        dummy_input = torch.randn(input_size)
        dummy_output = model(dummy_input)
        model_pre_fc_shape = dummy_output.size(1)
        
        models_list = []
        for task_classes in task_outputs:
            model_i = nn.Sequential(
                model,
                nn.Linear(in_features=model_pre_fc_shape, out_features=task_classes)
            )
            models_list.append(model_i)
        
        self.models = nn.ModuleList(models_list)
    
    def get_param_groups(self):
        """ Get parameter groups for each task specific network

        Returns:
            _type_: a list of lists of related params from all tasks specific networks
        """
        param_groups = []
        for out in zip(*[model.named_parameters() for model in self.models]):
            if 'weight' in out[0][0]:
                param_groups.append(
                    [
                        out[i][1]
                        for i in range(len(out))
                    ]
                )
        return param_groups

    def soft_loss(self):
        param_groups = self.get_param_groups()

        soft_sharing_loss = torch.tensor(0.)
        for params in param_groups:
            soft_sharing_loss += torch.norm(params[0] - params[1], p='fro')

        return soft_sharing_loss

    def forward(self, x):
        x = (self.model(x[0]), x[1])
        fc_layer = self.fc[x[1]]
        x = (fc_layer(x[0]), x[1])
        return x

#################################################################################################################################################################
###                                                      Custom Soft Parameter Sharing                                                                ### end ###
#################################################################################################################################################################
