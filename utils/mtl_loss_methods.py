import sys
import torch
import torch.nn as nn
from typing import List


################################################################################################################################################################
###                                                Different Methods for Multitask Loss Calculation                                                ### start ###
################################################################################################################################################################

class MultipleOptimizer(object):
    # https://discuss.pytorch.org/t/two-optimizers-for-one-model/11085/6
    def __init__(self, *op):
        self.optimizers = op

    def zero_grad(self):
        for op in self.optimizers:
            op.zero_grad()

    def step(self):
        for op in self.optimizers:
            op.step()

# opt = MultipleOptimizer(optimizer1(params1, lr=lr1), 
#                         optimizer2(params2, lr=lr2))

# loss.backward()
# opt.zero_grad()
# opt.step()

###################################################################################################################################################
###___________________________________________ Average Loss Calculation ________________________________________________________________________###
###################################################################################################################################################
def get_average_loss(task_losses_per_sample: List[float]):
    multitask_loss = torch.cat(task_losses_per_sample).mean()
    return multitask_loss

class AverageMTLLoss(nn.Module):
    def __init__(self) -> None:
        super(AverageMTLLoss, self).__init__()
        
    def forward(self, losses_per_task: List[torch.Tensor]):
        # losses = torch.cat(tensors=losses_per_task)
        # Convert the list of tensors into a single tensor
        losses = torch.stack(losses_per_task)
        mtl_loss = losses.mean()
        return mtl_loss

###################################################################################################################################################
###________________________________________ Uncertainty Weighted Loss Calculation ______________________________________________________________###
###################################################################################################################################################
def get_uncertainty_weighting(num_tasks: int, task_losses_per_sample: List[torch.Tensor], log_vars: List[torch.Tensor]):
    loss_sum = 0
    for task in range(num_tasks):
        coeff = torch.exp(-2*log_vars[task])
        const = log_vars[task]
        task_loss = task_losses_per_sample[task]
        loss_sum += coeff * task_loss + const
    multitask_loss = loss_sum / num_tasks
    return multitask_loss

class UncertaintyWeightingMTLLoss(nn.Module):
    def __init__(self, num_tasks: int):
        super(UncertaintyWeightingMTLLoss, self).__init__()
        params = torch.ones(num_tasks, requires_grad=True)
        self.params = torch.nn.Parameter(params)

    def forward(self, losses_per_task: List[torch.Tensor]):
        loss_midstep = []
        for task, loss in enumerate(losses_per_task):
            coeff = torch.exp(-2*self.params[task])
            const = self.params[task]
            loss_midstep_helper = coeff * loss + const
            loss_midstep.append(loss_midstep_helper)
        loss_sum = sum(loss_midstep)
        return loss_sum

#################################################################################################################################################
###________________________________________ Automatic Weighted Loss Calculation ______________________________________________________________###
#################################################################################################################################################
def get_automatic_weighting(num_tasks: int, task_losses_per_sample: List[torch.Tensor], log_vars: List[torch.Tensor]):
    loss_sum = 0
    for task in range(num_tasks):
        loss_sum += 0.5 / (log_vars[task] ** 2) * task_losses_per_sample[task] + torch.log(1 + log_vars[task] ** 2)
    multitask_loss = loss_sum / num_tasks
    return multitask_loss

class AutomaticWeightingMTLLoss(nn.Module):
    def __init__(self, num_tasks: int):
        super(AutomaticWeightingMTLLoss, self).__init__()
        params = torch.ones(num_tasks, requires_grad=True)
        self.params = torch.nn.Parameter(params)

    def forward(self, losses_per_task: List[torch.Tensor]):
        loss_midstep = []
        for task, loss in enumerate(losses_per_task):
            loss_midstep.append(0.5 / (self.params[task] ** 2) * loss + torch.log(1 + self.params[task] ** 2))
        loss_sum = sum(loss_midstep)
        return loss_sum

class AutomaticMTLLoss_LWS(nn.Module):
    def __init__(self, num_tasks: int):
        super(AutomaticMTLLoss_LWS, self).__init__()
        nes_params = torch.ones(num_tasks, requires_grad=True)
        self.nes_params = torch.nn.Parameter(nes_params)
        sgd_params = torch.ones(num_tasks, requires_grad=True)
        self.sgd_params = torch.nn.Parameter(sgd_params)
        self.nes_or_sgd = "sgd"

    def change_nes_or_sgd(self):
        if self.nes_or_sgd == "nes":
            self.nes_or_sgd = "sgd"
        elif self.nes_or_sgd == "sgd":
            self.nes_or_sgd = "nes"
        else:
            print("Wrong optimizer! Options: nes, sgd")
            sys.exit()
        return None
    
    def forward(self, losses_per_task: List[torch.Tensor]):
        if self.nes_or_sgd == "nes":
            loss_midstep = []
            for task, loss in enumerate(losses_per_task):
                loss_midstep.append(0.5 / (self.nes_params[task] ** 2) * loss + torch.log(1 + self.nes_params[task] ** 2))
            loss_sum = sum(loss_midstep)
        elif self.nes_or_sgd == "sgd":
            loss_midstep = []
            for task, loss in enumerate(losses_per_task):
                loss_midstep.append(0.5 / (self.sgd_params[task] ** 2) * loss + torch.log(1 + self.sgd_params[task] ** 2))
            loss_sum = sum(loss_midstep)
        else:
            print("Wrong optimizer! Options: nes, sgd")
        return loss_sum

###########################################################################################################################################################
###________________________________________ Revised Uncertainty Weighted Loss Calculation ______________________________________________________________###
###########################################################################################################################################################
def get_revised_uncertainty_weighting(num_tasks: int, task_losses_per_sample: List[torch.Tensor], log_vars: List[torch.Tensor]):
    loss_sum = 0
    for task in range(num_tasks):
        coeff = torch.exp(-2*log_vars[task]) 
        const = torch.log(1 + 2*log_vars[task])
        task_loss = task_losses_per_sample[task]
        loss_sum += coeff * task_loss + const
    multitask_loss = loss_sum / num_tasks
    return multitask_loss

class RevisedUncertaintyWeightingMTLLoss(nn.Module):
    def __init__(self, num_tasks: int):
        super(RevisedUncertaintyWeightingMTLLoss, self).__init__()
        params = torch.ones(num_tasks, requires_grad=True)
        self.params = torch.nn.Parameter(params)

    def forward(self, losses_per_task: List[torch.Tensor]):
        loss_midstep = []
        for task, loss in enumerate(losses_per_task):
            coeff = torch.exp(-2*self.params[task]) 
            const = torch.log(1 + 2*self.params[task])
            loss_midstep_helper = coeff * loss + const
            loss_midstep.append(loss_midstep_helper)
        loss_sum = sum(loss_midstep)
        return loss_sum

######################################################################################################################################################################
###________________________________________ Restrained Revised Uncertainty Weighted Loss Calculation ______________________________________________________________###
######################################################################################################################################################################
def get_restrained_revised_uncertainty_weighting(num_tasks: int, task_losses_per_sample: List[torch.Tensor], log_vars: List[torch.Tensor], fi: int):
    loss_sum = 0
    for task in range(num_tasks):
        if log_vars[task] < -0.5:
            print(200*"-")
            print(200*"~")
            print(f"Here is the nan value and it is {log_vars[task]} so it gives {1+2*log_vars[task]} and finally {torch.log(1+2*log_vars[task])}")
            print(200*"~")
            print(200*"-")
        coeff = torch.exp(-2*log_vars[task]) 
        const = torch.log(1 + 2*log_vars[task])
        task_loss = task_losses_per_sample[task]
        loss_sum += coeff * task_loss + const
    sum_of_abs_log_vars = 0
    for log_variable in log_vars:
        sum_of_abs_log_vars += abs(log_variable)
    loss_sum = loss_sum + abs(fi - sum_of_abs_log_vars)
    multitask_loss = loss_sum / num_tasks
    return multitask_loss

class RestrainedRevisedUncertaintyWeightingMTLLoss(nn.Module):
    def __init__(self, num_tasks: int, fi: int):
        super(RestrainedRevisedUncertaintyWeightingMTLLoss, self).__init__()
        params = torch.ones(num_tasks, requires_grad=True)
        self.params = torch.nn.Parameter(params)
        self.fi = fi

    def forward(self, losses_per_task: List[torch.Tensor]):
        loss_midstep = []
        for task, loss in enumerate(losses_per_task):
            coeff = torch.exp(-2*self.params[task]) 
            const = torch.log(1 + 2*self.params[task])
            loss_midstep_helper = coeff * loss + const
            loss_midstep.append(loss_midstep_helper)
        loss_sum = sum(loss_midstep)
        sum_of_abs_log_vars = 0
        for log_variable in self.params:
            sum_of_abs_log_vars += abs(log_variable)
        loss_sum = loss_sum + abs(self.fi - sum_of_abs_log_vars)
        return loss_sum

#####################################################################################################################################################
###________________________________________ Dynamic Weight Average Loss Calculation ______________________________________________________________###
#####################################################################################################################################################
def get_dynamic_weight_average(num_tasks: int, task_losses_per_sample: List[torch.Tensor], lambda_weight: torch.Tensor, dwa_step: int):
    loss_sum = 0
    for task in range(num_tasks):
        coeff = lambda_weight[task, dwa_step]
        task_loss = task_losses_per_sample[task]
        loss_sum += coeff * task_loss
    multitask_loss = loss_sum / num_tasks
    return multitask_loss

class DynamicWeightAverageMTLLoss(nn.Module):
    def __init__(self, num_tasks: int, dwa_step: int, dwa_steps: int, T: int, K: int):
        super(DynamicWeightAverageMTLLoss, self).__init__()
        self.num_tasks = num_tasks 
        self.dwa_step = dwa_step
        self.T = T
        self.K = K
        self.avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
        self.lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
    
    def init_lambda_weight(self):
        index = self.dwa_step
        if index == 0 or index == 1:
            self.lambda_weight[:, index] = 1.0 
        else:
            wk_t_1_all = []
            sum_exp_wk_t_1 = 0
            for task in range(self.num_tasks):
                wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                wk_t_1_all.append(wk_t_1)
                sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
            for task in range(self.num_tasks):
                self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        return None
    
    def increment_dwa_step(self):
        self.dwa_step += 1
        return None

    def update_avg_cost(self, losses_per_task: List[torch.Tensor]):
        for task, loss in enumerate(losses_per_task):
            self.avg_cost[self.dwa_step, task] = loss
        return None

    def forward(self, losses_per_task: List[torch.Tensor]):
        loss_midstep = []
        for task, loss in enumerate(losses_per_task):
            coeff = self.lambda_weight[task, self.dwa_step]
            loss_midstep_helper = coeff * loss
            loss_midstep.append(loss_midstep_helper)
        loss_sum = sum(loss_midstep)
        return loss_sum

class DWA_LWS_MTLLoss(nn.Module):
    def __init__(self, num_tasks: int, dwa_step: int, dwa_steps: int, T: int, K: int):
        super(DWA_LWS_MTLLoss, self).__init__()
        self.num_tasks = num_tasks 
        self.dwa_step = dwa_step
        self.T = T
        self.K = K
        self.nes_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
        self.nes_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
        self.sgd_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
        self.sgd_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
        self.nes_or_sgd = "sgd"
    
    def init_lambda_weight(self):
        index = self.dwa_step
        if index == 0 or index == 1:
            self.nes_lambda_weight[:, index] = 1.0 
            self.sgd_lambda_weight[:, index] = 1.0 
        else:
            nes_wk_t_1_all, sgd_wk_t_1_all = [], []
            nes_sum_exp_wk_t_1, sgd_sum_exp_wk_t_1 = 0, 0
            for task in range(self.num_tasks):
                nes_wk_t_1 = self.nes_avg_cost[index - 1, task] / self.nes_avg_cost[index - 2, task] 
                nes_wk_t_1_all.append(nes_wk_t_1)
                nes_sum_exp_wk_t_1 += torch.exp(nes_wk_t_1 / self.T)
                sgd_wk_t_1 = self.sgd_avg_cost[index - 1, task] / self.sgd_avg_cost[index - 2, task] 
                sgd_wk_t_1_all.append(sgd_wk_t_1)
                sgd_sum_exp_wk_t_1 += torch.exp(sgd_wk_t_1 / self.T)
            for task in range(self.num_tasks):
                self.nes_lambda_weight[task, index] = ( self.K * torch.exp(nes_wk_t_1_all[task] / self.T) ) / nes_sum_exp_wk_t_1
                self.sgd_lambda_weight[task, index] = ( self.K * torch.exp(sgd_wk_t_1_all[task] / self.T) ) / sgd_sum_exp_wk_t_1
        return None
    
    def increment_dwa_step(self):
        self.dwa_step += 1
        return None
    
    def change_nes_or_sgd(self):
        if self.nes_or_sgd == "nes":
            self.nes_or_sgd = "sgd"
        elif self.nes_or_sgd == "sgd":
            self.nes_or_sgd = "nes"
        else:
            print("Wrong optimizer! Options: nes, sgd")
            sys.exit()
        return None

    def update_nes_avg_cost(self, losses_per_task: List[torch.Tensor]):
        for task, loss in enumerate(losses_per_task):
            self.nes_avg_cost[self.dwa_step, task] = loss
        return None
    
    def update_sgd_avg_cost(self, losses_per_task: List[torch.Tensor]):
        for task, loss in enumerate(losses_per_task):
            self.sgd_avg_cost[self.dwa_step, task] = loss
        return None

    def forward(self, losses_per_task: List[torch.Tensor]):
        if self.nes_or_sgd == "nes":
            loss_midstep = []
            for task, loss in enumerate(losses_per_task):
                coeff = self.nes_lambda_weight[task, self.dwa_step]
                loss_midstep_helper = coeff * loss
                loss_midstep.append(loss_midstep_helper)
            loss_sum = sum(loss_midstep)
        elif self.nes_or_sgd == "sgd":
            loss_midstep = []
            for task, loss in enumerate(losses_per_task):
                coeff = self.sgd_lambda_weight[task, self.dwa_step]
                loss_midstep_helper = coeff * loss
                loss_midstep.append(loss_midstep_helper)
            loss_sum = sum(loss_midstep)
        else:
            print("Wrong optimizer! Options: nes, sgd")
            sys.exit()
        return loss_sum

# class DWA_Accuracy_MTLLoss(nn.Module):
#     def __init__(self, num_tasks: int, dwa_step: int, dwa_steps: int, T: int, K: int):
#         super(DWA_Accuracy_MTLLoss, self).__init__()
#         self.num_tasks = num_tasks 
#         self.dwa_step = dwa_step
#         self.T = T
#         self.K = K
#         self.avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
#         self.lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
    
#     def init_lambda_weight(self):
#         index = self.dwa_step
#         if index == 0 or index == 1:
#             self.lambda_weight[:, index] = 1.0 
#         else:
#             wk_t_1_all = []
#             sum_exp_wk_t_1 = 0
#             for task in range(self.num_tasks):
#                 wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
#                 wk_t_1_all.append(wk_t_1)
#                 sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
#             for task in range(self.num_tasks):
#                 self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
#         return None
    
#     def increment_dwa_step(self):
#         self.dwa_step += 1
#         return None

#     def update_avg_cost(self, losses_per_task: List[torch.Tensor]):
#         for task, loss in enumerate(losses_per_task):
#             self.avg_cost[self.dwa_step, task] = loss
#         return None

#     def forward(self, losses_per_task: List[torch.Tensor]):
#         loss_midstep = []
#         for task, loss in enumerate(losses_per_task):
#             coeff = self.lambda_weight[task, self.dwa_step]
#             loss_midstep_helper = coeff * loss
#             loss_midstep.append(loss_midstep_helper)
#         loss_sum = sum(loss_midstep)
#         return loss_sum
    
###################################################################################################################################################################
###________________________ Restrained Revised Uncertainty Weighted & Dynamic Weight Average Loss Calculation __________________________________________________###
###################################################################################################################################################################

def get_rruw_dwa(num_tasks: int, task_losses_per_sample: List[torch.Tensor], log_vars: List[torch.Tensor], lambda_weight: torch.Tensor, dwa_step: int, fi: int):
    ###################################################
    ###         Optimized Variable : log(a_i)       ###
    ###################################################
    loss_sum = 0
    for task in range(num_tasks):
        coeff_1 = lambda_weight[task, dwa_step]
        coeff_2 = torch.exp(-2*log_vars[task])
        coeff = coeff_1 + coeff_2
        const = torch.log(1 + 2*log_vars[task])
        task_loss = task_losses_per_sample[task]
        loss_sum += coeff * task_loss + const
    sum_of_abs_log_vars = 0
    for log_variable in log_vars:
        sum_of_abs_log_vars += abs(log_variable)
    loss_sum = loss_sum + abs(fi - sum_of_abs_log_vars)
    multitask_loss = (loss_sum / (2*num_tasks))
    ###################################################
    ###            Optimized Variable : a_i         ###
    ###################################################
    # loss_sum = 0 
    # for task in range(num_tasks):
    #     coeff_1 = lambda_weight[task, epoch]
    #     print(f"coeff_1 {coeff_1}")
    #     coeff_2 = torch.exp(-torch.log((log_vars[task]**2)))
    #     print(f"coeff_2 {coeff_2}")
    #     coeff = coeff_1 + coeff_2
    #     print(f"coeff {coeff}")
    #     const = torch.log(1 + torch.log(log_vars[task]**2))
    #     print(f"const {const}")
    #     task_loss = task_losses_per_sample[task]
    #     print(f"task_loss {task_loss}")
    #     loss_sum += coeff * task_loss + const
    #     print(f"loss_sum {loss_sum}")
    
    # sum_of_abs_log_vars = 0
    # for log_variable in log_vars:
    #     a_i_2 = log_variable**2
    #     print(f"a_i_2 {a_i_2}")
    #     a_i = a_i_2 / 2
    #     print(f"a_i {a_i}")
    #     sum_of_abs_log_vars += abs(torch.log(a_i))
    #     print(f"sum_of_abs_log_vars {sum_of_abs_log_vars}")
    
    # loss_sum = loss_sum + abs(fi - sum_of_abs_log_vars)
    # print(f"loss_sum {loss_sum}")
    
    # multitask_loss = loss_sum / num_tasks
    return multitask_loss

class RRUW_DWA_MTLLoss(nn.Module):
    def __init__(self, num_tasks: int, dwa_step: int, dwa_steps: int, T: int, K: int, fi: int):
        super(RRUW_DWA_MTLLoss, self).__init__()
        self.num_tasks = num_tasks 
        self.dwa_step = dwa_step
        self.T = T
        self.K = K
        self.fi = fi
        self.avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
        self.lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
        params = torch.ones(num_tasks, requires_grad=True)
        self.params = torch.nn.Parameter(params)
    
    def init_lambda_weight(self):
        index = self.dwa_step
        if index == 0 or index == 1:
            self.lambda_weight[:, index] = 1.0 
        else:
            wk_t_1_all = []
            sum_exp_wk_t_1 = 0
            for task in range(self.num_tasks):
                wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                wk_t_1_all.append(wk_t_1)
                sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
            for task in range(self.num_tasks):
                self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        return None
    
    def increment_dwa_step(self):
        self.dwa_step += 1
        return None

    def update_avg_cost(self, losses_per_task: List[torch.Tensor]):
        for task, loss in enumerate(losses_per_task):
            self.avg_cost[self.dwa_step, task] = loss
        return None
    
    def forward(self, losses_per_task: List[torch.Tensor]):
        loss_midstep = []
        for task, loss in enumerate(losses_per_task):
            coeff_1 = self.lambda_weight[task, self.dwa_step]
            coeff_2 = torch.exp(-2*self.params[task])
            coeff = coeff_1 + coeff_2
            const = torch.log(1 + 2*self.params[task])
            loss_midstep_helper = coeff * loss + const
            loss_midstep.append(loss_midstep_helper)
        loss_sum = sum(loss_midstep)
        sum_of_abs_params_midstep = []
        for param in self.params:
            sum_of_abs_params_midstep.append(abs(param))
        sum_of_abs_params = sum(sum_of_abs_params_midstep)
        loss_sum = loss_sum + abs(self.fi - sum_of_abs_params)
        return loss_sum

#TODO: DATE 1110 Implement RRUW_DWA_LWS_MTLLoss
class RRUW_DWA_LWS_MTLLoss(nn.Module):
    def __init__(self, num_tasks: int, dwa_step: int, dwa_steps: int, T: int, K: int, fi: int):
        super(RRUW_DWA_LWS_MTLLoss, self).__init__()
        self.num_tasks = num_tasks 
        self.dwa_step = dwa_step
        self.T = T
        self.K = K
        self.fi = fi
        self.avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
        self.lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
        params = torch.ones(num_tasks, requires_grad=True)
        self.params = torch.nn.Parameter(params)
    
    def init_lambda_weight(self):
        index = self.dwa_step
        if index == 0 or index == 1:
            self.lambda_weight[:, index] = 1.0 
        else:
            wk_t_1_all = []
            sum_exp_wk_t_1 = 0
            for task in range(self.num_tasks):
                wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                wk_t_1_all.append(wk_t_1)
                sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
            for task in range(self.num_tasks):
                self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        return None
    
    def increment_dwa_step(self):
        self.dwa_step += 1
        return None

    def update_avg_cost(self, losses_per_task: List[torch.Tensor]):
        for task, loss in enumerate(losses_per_task):
            self.avg_cost[self.dwa_step, task] = loss
        return None
    
    def forward(self, losses_per_task: List[torch.Tensor]):
        loss_midstep = []
        for task, loss in enumerate(losses_per_task):
            coeff_1 = self.lambda_weight[task, self.dwa_step]
            coeff_2 = torch.exp(-2*self.params[task])
            coeff = coeff_1 + coeff_2
            const = torch.log(1 + 2*self.params[task])
            loss_midstep_helper = coeff * loss + const
            loss_midstep.append(loss_midstep_helper)
        loss_sum = sum(loss_midstep)
        sum_of_abs_params_midstep = []
        for param in self.params:
            sum_of_abs_params_midstep.append(abs(param))
        sum_of_abs_params = sum(sum_of_abs_params_midstep)
        loss_sum = loss_sum + abs(self.fi - sum_of_abs_params)
        return loss_sum

###########################################################################################################################################
###___________________________________________ Multitask Loss Calculation ______________________________________________________________###
###########################################################################################################################################
def get_multitask_loss(
        loss_method: str, 
        num_tasks: int, 
        task_losses_per_sample: List[torch.Tensor], 
        log_vars: List[torch.Tensor], 
        lambda_weight: torch.Tensor, 
        dwa_step: int, 
        fi: int
    ):
    if loss_method == "average":
        multitask_loss = get_average_loss(task_losses_per_sample=task_losses_per_sample)

    elif loss_method == "uncertainty_weighting":
        multitask_loss = get_uncertainty_weighting(num_tasks=num_tasks, task_losses_per_sample=task_losses_per_sample, log_vars=log_vars)

    elif loss_method == "automatic_weighting":
        multitask_loss = get_automatic_weighting(num_tasks=num_tasks, task_losses_per_sample=task_losses_per_sample, log_vars=log_vars)

    elif loss_method == "revised_uncertainty_weighting":
        multitask_loss = get_revised_uncertainty_weighting(num_tasks=num_tasks, task_losses_per_sample=task_losses_per_sample, log_vars=log_vars)

    elif loss_method == "restrained_revised_uncertainty_weighting":
        multitask_loss = get_restrained_revised_uncertainty_weighting(num_tasks=num_tasks, task_losses_per_sample=task_losses_per_sample, log_vars=log_vars, fi=fi)

    elif loss_method == "dynamic_weight_average":
        multitask_loss = get_dynamic_weight_average(num_tasks=num_tasks, task_losses_per_sample=task_losses_per_sample, lambda_weight=lambda_weight, dwa_step=dwa_step)

    elif loss_method == "rruw_dwa":
        multitask_loss = get_rruw_dwa(num_tasks=num_tasks, task_losses_per_sample=task_losses_per_sample, log_vars=log_vars, lambda_weight=lambda_weight, dwa_step=dwa_step, fi=fi)

    else:
        print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa") 

    return multitask_loss

def get_multitask_loss_method(loss_method: str, num_tasks: int, dwa_step: int, dwa_steps: int, T: int, K: int, fi: int):
    if loss_method == "average":
        multitask_loss_method = AverageMTLLoss()
    elif loss_method == "uncertainty_weighting":
        multitask_loss_method = UncertaintyWeightingMTLLoss(num_tasks=num_tasks)
    elif loss_method == "automatic":
        multitask_loss_method = AutomaticWeightingMTLLoss(num_tasks=num_tasks)
    elif loss_method == "automatic_lws":
        multitask_loss_method = AutomaticMTLLoss_LWS(num_tasks=num_tasks)
    elif loss_method == "revised_uncertainty_weighting":
        multitask_loss_method = RevisedUncertaintyWeightingMTLLoss(num_tasks=num_tasks)
    elif loss_method == "restrained_revised_uncertainty_weighting":
        multitask_loss_method = RestrainedRevisedUncertaintyWeightingMTLLoss(num_tasks=num_tasks, fi=fi)
    elif loss_method == "dwa":
        multitask_loss_method = DynamicWeightAverageMTLLoss(num_tasks=num_tasks, dwa_step=dwa_step, dwa_steps=dwa_steps, T=T, K=K)
    elif loss_method == "rruw_dwa":
        multitask_loss_method = RRUW_DWA_MTLLoss(num_tasks=num_tasks, dwa_step=dwa_step, dwa_steps=dwa_steps, T=T, K=K, fi=fi)
    elif loss_method == "dwa_lws":
        multitask_loss_method = DWA_LWS_MTLLoss(num_tasks=num_tasks, dwa_step=dwa_step, dwa_steps=dwa_steps, T=T, K=K)
    elif loss_method == "rruw_dwa_lws":
        multitask_loss_method = RRUW_DWA_LWS_MTLLoss(num_tasks=num_tasks, dwa_step=dwa_step, dwa_steps=dwa_steps, T=T, K=K, fi=fi)
    else:
        print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")
    return multitask_loss_method

################################################################################################################################################################
###                                                Different Methods for Multitask Loss Calculation                                                  ### end ###
################################################################################################################################################################
