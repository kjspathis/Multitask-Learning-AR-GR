from collections import defaultdict
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from dataloaders.multitask.task_routing import get_routing_probs, task_routing_apply, learned_task_routing_apply 


def taskbatch_to_device(batch, device):
    """ Function   : Pass features and labels to device to speed the training

        Parameters : batch (dictionary (keys:ints , values:list of tensors), where keys=(id of task) and value[0]=features, value[1]=labels)
                     device (string - specify gpu or cpu)
    
        Return     : (dictionary of the form {0: [x, y], 7: [x, y]})
    """ 
    return {k: (x.to(device), y.to(device)) for k, (x, y) in batch.items()}

def entropy(probs):
    """ Function   : Entropy of PMFs in the last dimension of the given array

        Parameters : probs (tensor)
    
        Return     : (tensor)
    """
    return -(probs * probs.log()).sum(-1)

def model_entropy(model):
    """ Function   : Calculate model's entropy

        Parameters : model (object of a class inheriting from nn.Module)
    
        Return     : (tensor)
    """
    probs = get_routing_probs(model)
    ent = [entropy(p) for p in probs]
    if ent:
        return torch.cat(ent).mean().item()
    else:
        return float('nan')

def reset_parameters(mod):
    """ Function   : Reset the models parameters

        Parameters : mod (object of a class inheriting from nn.Module)
    
        Return     : -
    """
    if hasattr(mod, 'reset_parameters'):
        mod.reset_parameters()

def accuracy(logits, y, *args, **kwargs):
    """ Function   : 

        Parameters : logits ()
                     y ()
                     *args (unknown number of arguments)
                     **kwargs (unknown number of keyword arguments)
    
        Return     : (float tensor)
    """
    return (logits.argmax(1) == y).to(torch.float32)

def pass_batch_to_device(
        batch, 
        device
    ):
    """Pass the variables to device

    Args:
        batch (Dict[int,Tuple[torch.Tensor,torch.Tensor]]): 

    Returns:
        dict: 
    """
    return {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}

def pass_through_model(
        model, 
        batch, 
        loss_fn, 
        backward
    ):
    losses = []
    for task, (x, y) in batch.items():
        batch_size, channels, frames, height, width = x.size()
        
        with torch.set_grad_enabled(backward):
            out, task = model((x, task))
            loss = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
        if backward:
            loss.mean().backward() 
        
        losses.append(loss.detach())
    
    return torch.cat(losses,dim=0).mean()

##################################################################################################################################################################
###                                                          Different Multitask Loss Functions                                                      ### start ###
##################################################################################################################################################################

def get_uncertainty_loss(
        losses_per_tasks, 
        log_variables
    ):
    loss_sum = 0
    for loss_per_task, log_variable in zip(losses_per_tasks,log_variables):
        precision = torch.exp(-log_variable)
        loss_sum += torch.sum(precision * loss_per_task + log_variable, -1)
    multi_loss = torch.mean(loss_sum)
    return multi_loss

def get_automatic_weighted_loss(
        losses_per_tasks, 
        log_variables
    ):
    loss_sum = 0
    for loss_per_task, log_variable in zip(losses_per_tasks,log_variables):
        loss_sum += 0.5 / (log_variable ** 2) * loss_per_task + torch.log(1 + log_variable ** 2)
    multi_loss = torch.mean(loss_sum)
    return multi_loss

def get_revised_uncertainty_loss(
        losses_per_tasks,
        log_variables
    ):
    loss_sum = 0
    for loss_per_task, log_variable in zip(losses_per_tasks,log_variables):
        log_variable_2 = log_variable ** 2
        coeff = 1/log_variable_2 
        constant = torch.log(1 + torch.log(log_variable_2))
        loss_sum += coeff * loss_per_task + constant
    multi_loss = torch.mean(loss_sum)
    return multi_loss

def get_restrained_revised_uncertainty_loss(
        losses_per_tasks,
        log_variables
    ):
    loss_sum = 0
    for loss_per_task, log_variable in zip(losses_per_tasks,log_variables):
        log_variable_2 = log_variable ** 2
        coeff = 1/log_variable_2 
        constant = torch.log(1 + torch.log(log_variable_2))
        loss_sum += coeff * loss_per_task + constant
    multi_loss = torch.mean(loss_sum)
    return multi_loss

def multitask_loss_calculation(loss_method: str, sample_losses: list, log_variables: list):
    if loss_method == "average":
        multitask_loss = torch.cat(sample_losses).mean()
    elif loss_method == "uncertainty_weighting":
        multitask_loss = get_uncertainty_loss(
            losses_per_tasks=sample_losses,
            log_variables=log_variables
        )
    elif loss_method == "automatic_weighting":
        multitask_loss = get_automatic_weighted_loss(
            losses_per_tasks=sample_losses,
            log_variables=log_variables
        )
    elif loss_method == "revised_uncertainty_weighting":
        multitask_loss = get_revised_uncertainty_loss(
            losses_per_tasks=sample_losses,
            log_variables=log_variables
        ) 
    elif loss_method == "restrained_revised_uncertainty_weighting":
        multitask_loss = None  
    elif loss_method == "dynamic_weight_average":
        multitask_loss = None
    elif loss_method == "rruw_dwa":
        multitask_loss = None
    else:
        print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")
        multitask_loss = None
    return multitask_loss

################################################################################################################################################################
###                                                          Different Multitask Loss Functions                                                      ### end ###
################################################################################################################################################################

################################################################################################################################################################
###                                       Multitask Model Train Validation Loop with Learned Weight Sharing                                        ### start ###
################################################################################################################################################################

#TODO: DATE 0929 fix the SGD Update with the backward and detach 
def multitask_model_train_val_loop_lws(
        model, 
        mtl_trainloaders, 
        mtl_valloader, 
        optimizer, 
        loss_fn, 
        loss_method,
        metric_fn, 
        num_tasks, 
        nes_samples, 
        nes_lr,  
        sgd_samples, 
        sgd_lr, 
        model_state, 
        csv_results_filename, 
        epochs, 
        checkpoint, 
        early_stopping_cut, 
        device
    ):
    """Multitask learning training and evaluation

    Args:
        model (_type_): _description_
        optimizer (_type_): _description_
        mtl_trainloader (_type_): _description_
        mtl_valloader (_type_): _description_
        mtl_testloader (_type_): _description_
        loss_fn (_type_): _description_
        metric_fn (_type_): _description_
        num_tasks (_type_): _description_
        sgd_samples (_type_): _description_
        sgd_lr (_type_): _description_
        nes_samples (_type_): _description_
        nes_lr (_type_): _description_
        device (_type_): _description_
    """

    model = model.to(device)
    
    #############################################################################################################################################
    ###                                    1st step: Define the loss method to calculate the multitask loss                         ### start ###
    #############################################################################################################################################

    if loss_method == "average":
        print("Average Loss")
        #optimizer_params = [{'params': model.parameters()}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)

    elif loss_method == "uncertainty_weighting":
        print("Uncertainty Loss")
        # Declare the log variables to optimize (param => log(σ^2))
        log_vars = []
        for i in range(num_tasks):
            log_var_i = torch.zeros((1,), requires_grad=True, device=device)
            log_vars.append(log_var_i)
        
        #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        for log_var in log_vars:
            optimizer_params.append(log_var)

    elif loss_method == "automatic_weighting":
        print("Automatic Weighted Loss")
        # Declare the log variables to optimize (param => log(σ^2))
        log_vars = []
        for i in range(num_tasks):
            log_var_i = torch.zeros((1,), requires_grad=True, device=device)
            log_vars.append(log_var_i)
        
        #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        for log_var in log_vars:
            optimizer_params.append(log_var)

    elif loss_method == "revised_uncertainty_weighting":
        print("RUW Loss")
        # Declare the log variables to optimize (param => log(σ^2))
        log_vars = []
        for i in range(num_tasks):
            log_var_i = torch.zeros((1,), requires_grad=True, device=device)
            log_vars.append(log_var_i)
        
        #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        for log_var in log_vars:
            optimizer_params.append(log_var)

    elif loss_method == "restrained_revised_uncertainty_weighting":
        print("RRUW Loss")
        fi = 2
        # Declare the log variables to optimize (param => log(σ^2))
        log_vars = []
        for i in range(num_tasks):
            log_var_i = torch.zeros((1,), requires_grad=True, device=device)
            log_vars.append(log_var_i)
        
        #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        for log_var in log_vars:
            optimizer_params.append(log_var)

    elif loss_method == "dynamic_weight_average":
        print("Dynamic Weight Average Loss")
        
        #optimizer_params = [{'params': model.parameters()}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        
        # Declare variables for dynamic weight averaging
        T = 2 
        K = num_tasks
        fi = 2
        nes_avg_cost = torch.zeros((epochs, num_tasks), dtype=torch.float32)
        nes_lambda_weight = torch.ones((num_tasks, epochs), dtype=torch.float32)
        sgd_avg_cost = torch.zeros((epochs, num_tasks), dtype=torch.float32)
        sgd_lambda_weight = torch.ones((num_tasks, epochs), dtype=torch.float32)

    elif loss_method == "rruw_dwa":
        print("RRUW_DWA Loss")
        # Declare the log variables to optimize (param => log(σ^2))
        log_vars = []
        for i in range(num_tasks):
            log_var_i = torch.zeros((1,), requires_grad=True, device=device)
            log_vars.append(log_var_i)
        
        #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        for log_var in log_vars:
            optimizer_params.append(log_var)

        # Declare variables for dynamic weight averaging
        T = 2 
        K = num_tasks
        fi = 2
        nes_avg_cost = torch.zeros((epochs, num_tasks), dtype=torch.float32)
        nes_lambda_weight = torch.ones((num_tasks, epochs), dtype=torch.float32)
        sgd_avg_cost = torch.zeros((epochs, num_tasks), dtype=torch.float32)
        sgd_lambda_weight = torch.ones((num_tasks, epochs), dtype=torch.float32)

    else:
        print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
    
    optimizer = optimizer(optimizer_params, lr=sgd_lr)
    
    lr_scheduler = "ReduceLROnPlateau"
    if lr_scheduler == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, mode='min', factor=0.1, patience=4)
    elif lr_scheduler == "StepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=1000, gamma=0.1)   
    else:
        print("Wrong lr scheduler! Options: ReduceLROnPlateau, StepLR")
        
    ###########################################################################################################################################
    ###                                    1st step: Define the loss method to calculate the multitask loss                         ### end ###
    ###########################################################################################################################################

    #############################################################################################################################################
    ###                                                 2nd step: initialize a csv file                                             ### start ###
    #############################################################################################################################################   
   
    total_model_state = "/models/" + model_state + ".pth"   

    #________________________________ training stats on a csv file ________________________________# 
    train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
    train_header = ['Iteration', 'Epoch', 'Type', 'Loss']
    with open(train_file_path, 'w', newline='') as csv_train:
        train_writer = csv.writer(csv_train)
        train_writer.writerow(train_header) 
    
    #________________________________ validation stats on a csv file ________________________________#
    val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
    val_header = ['Epoch', 'Task', 'Loss', 'Metric']
    with open(val_file_path, 'w', newline='') as csv_val:
        val_writer = csv.writer(csv_val)
        val_writer.writerow(val_header)
    
    ###########################################################################################################################################
    ###                                                 2nd step: initialize a csv file                                             ### end ###
    ###########################################################################################################################################

    total_train_steps = 2000
    #total_val_steps = 2000
    min_val_loss, model_state_update = np.inf, 0
    early_stopping_counter = 0
    sgd_visualize = False
    
    nes_loss_per_epoch, sgd_loss_per_epoch = [], []
    sum_nes_loss_per_batch, sum_sgd_loss_per_batch = 0, 0
    len_nes_loss_per_batch, len_sgd_loss_per_batch = 0, 0
    
    # track the losses per task to update avg_cost
    nes_losses_per_tasks_per_epoch = [[] for _ in range(0,num_tasks)]
    sgd_losses_per_tasks_per_epoch = [[] for _ in range(0,num_tasks)]
    
    val_losses, val_metrics, val_entropies = [], [], []
    loss_per_task_val = [[] for _ in range(0,num_tasks)]
    metric_per_task_val = [[] for _ in range(0,num_tasks)]  
    
    for epoch in range(epochs):
        ####################################################################################
        #_______________________ DYNAMIC WEIGHT AVERAGING ____________________________start#
        ####################################################################################
        if loss_method == "dynamic_weight_average" or loss_method == "rruw_dwa":
            index = epoch
            if index == 0 or index == 1:
                nes_lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
                sgd_lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                nes_wk_t_1_all, sgd_wk_t_1_all = [], []
                nes_sum_exp_wk_t_1, sgd_sum_exp_wk_t_1 = 0, 0
                for task in range(num_tasks):
                    nes_wk_t_1 = nes_avg_cost[index - 1, task] / nes_avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    nes_wk_t_1_all.append(nes_wk_t_1)
                    nes_sum_exp_wk_t_1 += torch.exp(nes_wk_t_1 / T)
                    sgd_wk_t_1 = sgd_avg_cost[index - 1, task] / sgd_avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    sgd_wk_t_1_all.append(sgd_wk_t_1)
                    sgd_sum_exp_wk_t_1 += torch.exp(sgd_wk_t_1 / T)
                
                for task in range(num_tasks):
                    #sum_exp_wk_t_1 = sum([torch.exp(wk_t_1_all[i] / T) for i in range(num_tasks)])
                    nes_lambda_weight[task, index] = ( K * torch.exp(nes_wk_t_1_all[task] / T) ) / nes_sum_exp_wk_t_1
                    sgd_lambda_weight[task, index] = ( K * torch.exp(sgd_wk_t_1_all[task] / T) ) / sgd_sum_exp_wk_t_1
        ####################################################################################
        #_______________________ DYNAMIC WEIGHT AVERAGING ______________________________end#
        ####################################################################################

        print("*"*100)
        print("*****"," "*31,"Train Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*31,"*****")
        print("*"*100)
        nes_loss_per_batch, sgd_loss_per_batch = [], []
        
        # track the losses per task to update avg_cost
        nes_losses_per_tasks_per_batch = [[] for _ in range(0,num_tasks)]
        sgd_losses_per_tasks_per_batch = [[] for _ in range(0,num_tasks)]
        
        mtl_trainloader = iter(mtl_trainloaders[epoch])
        for idx, batch in enumerate(mtl_trainloader):
            if( idx % 2 == 0):
                ################################################################################################################
                ###                                     3rd step: NES UPDATE                                       ### start ###
                ################################################################################################################
                sgd_visualize = False
                model.eval()
                learned_task_routing_apply(model, lambda m: m.clear_routing_history())
                
                batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
                
                nes_losses_per_tasks_per_nes_sample = [[] for _ in range(0,num_tasks)]
                nes_samples_losses = []
                for nes_sample in range(nes_samples):
                    learned_task_routing_apply(model, lambda m: m.sample_routing(record=True))
                    nes_sample_losses_per_task = []
                    for task, (x, y) in batch_in_device.items():
                        batch_size, channels, frames, height, width = x.size()
                        with torch.set_grad_enabled(mode=False):
                            out, task = model((x, task))
                            nes_sample_loss_per_task = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(dim=1)
                            # loss shape : [batch_size]
                        nes_sample_losses_per_task.append(nes_sample_loss_per_task.mean()) 
                        # nes_sample_loss_per_task shape : [num tasks, batch_size]
                        nes_losses_per_tasks_per_nes_sample[task].append(nes_sample_loss_per_task.mean())
                        
                    ################################################################################################################
                    ###                3rd mid step: Calculate Multitask Loss with Different Methods                   ### start ###
                    ################################################################################################################
                    
                    if loss_method == "average":
                        multitask_loss = torch.cat(nes_sample_losses_per_task).mean()
                        nes_samples_losses.append(multitask_loss.detach())
                            
                    elif loss_method == "uncertainty_weighting":
                        nes_loss_sum = 0
                        for loss_per_task, log_variable in zip(nes_sample_losses_per_task,log_vars):
                            coeff = torch.exp(-2*log_variable)
                            const = log_variable
                            nes_loss_sum += coeff * loss_per_task + const
                        
                        #multitask_loss = torch.mean(nes_loss_sum)
                        multitask_loss = nes_loss_sum / num_tasks
                        nes_samples_losses.append(multitask_loss.detach())
                        
                    elif loss_method == "automatic_weighting":
                        nes_loss_sum = 0
                        for loss_per_task, log_variable in zip(nes_sample_losses_per_task,log_vars):
                            nes_loss_sum += 0.5 / (log_variable ** 2) * loss_per_task + torch.log(1 + log_variable ** 2)
                        
                        #multitask_loss = torch.mean(nes_loss_sum)
                        multitask_loss = nes_loss_sum / num_tasks
                        nes_samples_losses.append(multitask_loss.detach())
                        
                    elif loss_method == "revised_uncertainty_weighting":
                        nes_loss_sum = 0
                        for loss_per_task, log_variable in zip(nes_sample_losses_per_task,log_vars):
                            log_variable_2 = log_variable ** 2
                            coeff = 1/log_variable_2 
                            const = torch.log(1 + torch.log(log_variable_2))
                            nes_loss_sum += coeff * loss_per_task + const
                        
                        #multitask_loss = torch.mean(nes_loss_sum)
                        multitask_loss = nes_loss_sum / num_tasks
                        nes_samples_losses.append(multitask_loss.detach())
                        
                    elif loss_method == "restrained_revised_uncertainty_weighting":                        
                        nes_loss_sum = 0
                        for loss_per_task, log_variable in zip(nes_sample_losses_per_task,log_vars):
                            log_variable_2 = log_variable ** 2
                            coeff = 1/log_variable_2 
                            const = torch.log(1 + torch.log(log_variable_2))
                            nes_loss_sum += coeff * loss_per_task + const
                        
                        sum_of_abs_log_vars = 0
                        for log_variable in log_vars:
                            sum_of_abs_log_vars += abs(log_variable)
                        
                        nes_loss_sum = nes_loss_sum + abs(fi - sum_of_abs_log_vars)
                        
                        #multitask_loss = torch.mean(nes_loss_sum)
                        multitask_loss = nes_loss_sum / num_tasks
                        nes_samples_losses.append(multitask_loss.detach())
                        
                    elif loss_method == "dynamic_weight_average":
                        nes_loss_sum = 0
                        for task in range(num_tasks):
                            coeff = nes_lambda_weight[task, epoch]
                            nes_loss_sum += coeff * nes_sample_losses_per_task[task]

                        #multitask_loss = torch.mean(nes_loss_sum)
                        multitask_loss = nes_loss_sum / num_tasks
                        nes_samples_losses.append(multitask_loss.detach())
                        
                    elif loss_method == "rruw_dwa":
                        nes_loss_sum = 0
                        for task in range(num_tasks):
                            coeff_1 = nes_lambda_weight[task, epoch]
                            coeff_2 = torch.exp(-2*log_vars[task])
                            coeff = coeff_1 + coeff_2
                            const = torch.log(1 + 2*log_vars[task])
                            task_loss = nes_sample_losses_per_task[task]
                            nes_loss_sum += coeff * task_loss + const
                            
                        sum_of_abs_log_vars = 0
                        for log_variable in log_vars:
                            sum_of_abs_log_vars += abs(log_variable)
                        
                        nes_loss_sum = nes_loss_sum + abs(fi - sum_of_abs_log_vars)
                        
                        multitask_loss = nes_loss_sum / num_tasks
                        nes_samples_losses.append(multitask_loss.detach())
                        
                        
                    else:
                        print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa") 
                    
                    ##############################################################################################################
                    ###                3rd mid step: Calculate Multitask Loss with Different Methods                   ### end ###
                    ##############################################################################################################

                nes_samples_losses_stacked = torch.stack(nes_samples_losses)

                for task in range(num_tasks):
                    nes_losses_per_tasks_per_batch[task].append(np.mean(nes_losses_per_tasks_per_nes_sample[task]))
            
                #nes_samples_losses_stacked = torch.stack(nes_samples_losses)

                # print("nes samples losses stacked is: ", nes_samples_losses_stacked)
                # print("nes samples losses stacked size is: ", nes_samples_losses_stacked.size())
                
                descending_ranks = nes_samples_losses_stacked.argsort(descending=True).argsort()
                utilities = descending_ranks.to(torch.float32) / (descending_ranks.size(0) - 1) * 2 - 1
                learned_task_routing_apply(model, lambda m: m.update_routing_probs(utilities, nes_lr, p_min=0.001))
                
                nes_loss_per_batch.append(nes_samples_losses_stacked.mean().item())
                sum_nes_loss_per_batch += nes_samples_losses_stacked.mean().item()
                len_nes_loss_per_batch += 1
                if idx % checkpoint == 0 and idx != 0:
                    check_start = (idx-checkpoint)//2
                    check_end = idx//2
                    check_num = checkpoint//2
                    checkpoint_loss = sum(nes_loss_per_batch[check_start:check_end])/check_num
                    print ('Epoch [{}/{}], Step [{}/{}], NES Loss: {:.4f}'.format(epoch+1, epochs, idx+1, total_train_steps, checkpoint_loss))
                    train_results_row = [idx+1, epoch+1, 'NES', checkpoint_loss]
                    with open(train_file_path, 'a', newline='') as csv_train:
                        train_writer = csv.writer(csv_train)
                        train_writer.writerow(train_results_row)
                    sgd_visualize = True
                    # #TODO: bale to sto print
                    # for task in range(num_tasks):
                    #     nes_task_loss = sum(nes_losses_per_tasks_per_batch[task][check_start:check_end])/check_num
                    if loss_method == "dynamic_weight_average" or loss_method == "rruw_dwa":
                        for task in range(num_tasks):
                            nes_task_loss = sum(nes_losses_per_tasks_per_batch[task][check_start:check_end])/check_num
                            nes_avg_cost[epoch, task] = nes_task_loss
                
                ##############################################################################################################
                ###                                     3rd step: NES UPDATE                                       ### end ###
                ##############################################################################################################
       
            if( idx % 2 != 0):
                ################################################################################################################
                ###                                       4th step: SGD UPDATE                                     ### start ###
                ################################################################################################################
                optimizer.zero_grad()
                model.train()
                learned_task_routing_apply(model, lambda m: m.clear_routing_history())                    
                
                batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
                
                sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,num_tasks)]
                sgd_samples_losses = []
                for sgd_sample in range(sgd_samples):
                    learned_task_routing_apply(model, lambda m: m.sample_routing(record=True))
                    sgd_sample_losses_per_task = []
                    for task, (x, y) in batch_in_device.items():
                        batch_size, channels, frames, height, width = x.size()
                        with torch.set_grad_enabled(mode=True):
                            out, task = model((x, task))
                            sgd_loss_per_task = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                        #TODO: Should i keep it ?? Backward for each task for each SGD sample
                        sgd_loss_per_task.mean().backward()
                        sgd_sample_losses_per_task.append(sgd_loss_per_task.mean()) # .detach() because error occurs when you're trying to modify a tensor that requires gradients 
                        sgd_losses_per_tasks_per_sgd_sample[task].append(sgd_loss_per_task.mean())
                        
                    ################################################################################################################
                    ###                4th mid step: Calculate Multitask Loss with Different Methods                   ### start ###
                    ################################################################################################################

                    if loss_method == "average":
                        multitask_loss = torch.cat(sgd_sample_losses_per_task).mean()
                        sgd_samples_losses.append(multitask_loss)

                        # multitask_loss = multitask_loss.requires_grad_(True)
                        # multitask_loss.backward()
                    
                    elif loss_method == "uncertainty_weighting":
                        sgd_loss_sum = 0
                        for loss_per_task, log_variable in zip(sgd_sample_losses_per_task,log_vars):
                            # precision = torch.exp(-2*log_variable)
                            # nes_loss_sum += torch.sum(precision * loss_per_task + log_variable, -1)
                            coeff = torch.exp(-2*log_variable)
                            const = log_variable
                            sgd_loss_sum += coeff * loss_per_task + const
                        
                        #multitask_loss = torch.mean(nes_loss_sum)
                        multitask_loss = sgd_loss_sum / num_tasks
                        sgd_samples_losses.append(multitask_loss)

                        # multitask_loss = multitask_loss.requires_grad_(True)
                        # multitask_loss.backward()

                    elif loss_method == "automatic_weighting":
                        sgd_loss_sum = 0
                        for loss_per_task, log_variable in zip(sgd_sample_losses_per_task,log_vars):
                            sgd_loss_sum += 0.5 / (log_variable ** 2) * loss_per_task + torch.log(1 + log_variable ** 2)
                        
                        #multitask_loss = torch.mean(nes_loss_sum)
                        multitask_loss = sgd_loss_sum / num_tasks
                        sgd_samples_losses.append(multitask_loss)

                        # multitask_loss = multitask_loss.requires_grad_(True)
                        # multitask_loss.backward()

                    elif loss_method == "revised_uncertainty_weighting":
                        sgd_loss_sum = 0
                        for loss_per_task, log_variable in zip(sgd_sample_losses_per_task,log_vars):
                            log_variable_2 = log_variable ** 2
                            coeff = 1/log_variable_2 
                            const = torch.log(1 + torch.log(log_variable_2))
                            sgd_loss_sum += coeff * loss_per_task + const
                        
                        #multitask_loss = torch.mean(nes_loss_sum)
                        multitask_loss = sgd_loss_sum / num_tasks
                        sgd_samples_losses.append(multitask_loss)

                        # multitask_loss = multitask_loss.requires_grad_(True)
                        # multitask_loss.backward()

                    elif loss_method == "restrained_revised_uncertainty_weighting":                        
                        sgd_loss_sum = 0
                        for loss_per_task, log_variable in zip(sgd_sample_losses_per_task,log_vars):
                            log_variable_2 = log_variable ** 2
                            coeff = 1/log_variable_2 
                            const = torch.log(1 + torch.log(log_variable_2))
                            sgd_loss_sum += coeff * loss_per_task + const
                        
                        sum_of_abs_log_vars = 0
                        for log_variable in log_vars:
                            sum_of_abs_log_vars += abs(log_variable)
                        
                        sgd_loss_sum = sgd_loss_sum + abs(fi - sum_of_abs_log_vars)
                        
                        #multitask_loss = torch.mean(nes_loss_sum)
                        multitask_loss = sgd_loss_sum / num_tasks
                        sgd_samples_losses.append(multitask_loss)

                        # multitask_loss = multitask_loss.requires_grad_(True)
                        # multitask_loss.backward()

                    elif loss_method == "dynamic_weight_average":
                        sgd_loss_sum = 0
                        for task in range(num_tasks):
                            coeff = sgd_lambda_weight[task, epoch]
                            sgd_loss_sum += coeff * sgd_sample_losses_per_task[task]

                        #multitask_loss = torch.mean(nes_loss_sum)
                        multitask_loss = sgd_loss_sum / num_tasks
                        sgd_samples_losses.append(multitask_loss)

                        # multitask_loss = multitask_loss.requires_grad_(True)
                        # multitask_loss.backward()
                       
                    elif loss_method == "rruw_dwa":
                        sgd_loss_sum = 0
                        for task in range(num_tasks):
                            coeff_1 = sgd_lambda_weight[task, epoch]
                            coeff_2 = torch.exp(-2*log_vars[task])
                            coeff = coeff_1 + coeff_2
                            const = torch.log(1 + 2*log_vars[task])
                            task_loss = sgd_sample_losses_per_task[task]
                            sgd_loss_sum += coeff * task_loss + const
                            
                        sum_of_abs_log_vars = 0
                        for log_variable in log_vars:
                            sum_of_abs_log_vars += abs(log_variable)
                        
                        sgd_loss_sum = sgd_loss_sum + abs(fi - sum_of_abs_log_vars)
                        
                        multitask_loss = sgd_loss_sum / num_tasks
                        sgd_samples_losses.append(multitask_loss)
                        
                        # multitask_loss = multitask_loss.requires_grad_(True)
                        multitask_loss.backward()

                    else:
                        print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa") 
                    
                    
                    ##############################################################################################################
                    ###                4th mid step: Calculate Multitask Loss with Different Methods                   ### end ###
                    ##############################################################################################################

                for task in range(num_tasks):
                    sgd_losses_per_tasks_per_batch[task].append(np.mean(sgd_losses_per_tasks_per_sgd_sample[task]))
                
                task_routing_apply(model, lambda m: m.normalize_weight_gradients(num_tasks, sgd_samples))
                optimizer.step()
                
                sgd_samples_losses_stacked = torch.stack(sgd_samples_losses) 
                sgd_samples_losses_stacked = sgd_samples_losses_stacked.flatten()               
                
                sgd_loss_per_batch.append(sgd_samples_losses_stacked.mean().item())         
                sum_sgd_loss_per_batch += sgd_samples_losses_stacked.mean().item()          
                len_sgd_loss_per_batch += 1
                if sgd_visualize:
                    check_start = (idx-1-checkpoint)//2
                    check_end = (idx-1)//2
                    check_num = checkpoint//2
                    checkpoint_loss = sum(sgd_loss_per_batch[check_start:check_end])/check_num                   
                    print('Epoch [{}/{}], Step [{}/{}], SGD Loss: {:.4f}'.format(epoch+1, epochs, idx+1, total_train_steps, checkpoint_loss))
                    train_results_row = [idx+1, epoch+1, 'SGD', checkpoint_loss]
                    with open(train_file_path, 'a', newline='') as csv_train:
                        train_writer = csv.writer(csv_train)
                        train_writer.writerow(train_results_row)
                    if loss_method == "dynamic_weight_average" or loss_method == "rruw_dwa":
                        for task in range(num_tasks):
                            sgd_task_loss = sum(sgd_losses_per_tasks_per_batch[task][check_start:check_end])/check_num
                            sgd_avg_cost[epoch, task] = sgd_task_loss
            
                ##############################################################################################################
                ###                                       4th step: SGD UPDATE                                     ### end ###
                ##############################################################################################################

        nes_loss_per_epoch.append(sum_nes_loss_per_batch/len_nes_loss_per_batch)
        sgd_loss_per_epoch.append(sum_sgd_loss_per_batch/len_sgd_loss_per_batch)

        for task in range(num_tasks):
            nes_losses_per_tasks_per_epoch[task].append(np.mean(nes_losses_per_tasks_per_batch[task]))
            sgd_losses_per_tasks_per_epoch[task].append(np.mean(sgd_losses_per_tasks_per_batch[task]))

        ##########################################################################################################################
        ###                                         5th step: Validation Evaluation                                  ### start ###
        ##########################################################################################################################
        print("*"*100)
        print("*****"," "*28,"Validation Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*29,"*****")
        print("*"*100)
        
        model.eval()
        learned_task_routing_apply(model, lambda m: m.maximum_likelihood_routing())
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        for idx, batch in enumerate(mtl_valloader):
            batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
            for task, (x, y) in batch_in_device.items():
                with torch.no_grad():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = model((x, task))
                    loss = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        val_entropy = model_entropy(model)
        
        val_losses.append(val_loss)
        val_metrics.append(val_metric)
        val_entropies.append(val_entropy)
        
        val_results_row = [epoch+1, "ALL", val_loss, val_metric]
        with open(val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,num_tasks):
            loss_per_task_val[i].append(val_loss_per_task[i])
            metric_per_task_val[i].append(val_metric_per_task[i])
            val_results_row = [epoch+1, i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print("Epoch {} Task {} Test loss: {:.4f} Test metric: {:.4f}".format(epoch+1, i, val_loss_per_task[i], val_metric_per_task[i]))
        print(100*'-')
         
        probslist = [p.cpu().tolist() for p in get_routing_probs(model)]
        #self.probslist_val.append(probslist)
        
        if val_loss < min_val_loss:
            print(f'Validation Loss Decreased from {min_val_loss:.6f} to {val_loss:.6f}, Saving The Model...')
            min_val_loss = val_loss
            model_state_update+=1
            if model_state!="DONT SAVE":
                torch.save(model.state_dict(), total_model_state)
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= early_stopping_cut:
                print("$"*100)
                print("$$$$$"," "*28,"Early stopping at epoch",epoch+1," "*29,"$$$$$")
                print("$"*100)
                break

    print("The model updated its state a total of "+str(model_state_update)+" times!")

    ########################################################################################################################
    ###                                         5th step: Validation Evaluation                                  ### end ###
    ########################################################################################################################
    return model, nes_loss_per_epoch, sgd_loss_per_epoch  

##############################################################################################################################################################
###                                       Multitask Model Train Validation Loop with Learned Weight Sharing                                        ### end ###
##############################################################################################################################################################

#############################################################################################################################################################
#############################################################################################################################################################
#############################################################################################################################################################

#############################################################################################################################################################
###                                       Multitask Model Train Validation Loop with Full Weight Sharing                                        ### start ###
#############################################################################################################################################################

def multitask_model_train_val_loop_full(
        model, 
        mtl_trainloaders, 
        mtl_valloader, 
        optimizer, 
        loss_fn, 
        loss_method,
        metric_fn, 
        num_tasks, 
        lr, 
        model_state, 
        csv_results_filename, 
        epochs, 
        checkpoint, 
        early_stopping_cut, 
        device,
        #rank
    ):
    """Multitask learning training and evaluation

    Args:
        model (_type_): _description_
        optimizer (_type_): _description_
        mtl_trainloader (_type_): _description_
        mtl_valloader (_type_): _description_
        mtl_testloader (_type_): _description_
        loss_fn (_type_): _description_
        metric_fn (_type_): _description_
        num_tasks (_type_): _description_
        sgd_samples (_type_): _description_
        sgd_lr (_type_): _description_
        nes_samples (_type_): _description_
        nes_lr (_type_): _description_
        device (_type_): _description_
    """

    # For single processor
    model = model.to(device)

    # For multi processor
    # model = model.to(rank)
    # model = DDP(model, device_ids=[rank])
    
    
    if loss_method == "average":
        print("Average Loss")
        #optimizer_params = [{'params': model.parameters()}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)

    elif loss_method == "uncertainty_weighting":
        print("Uncertainty Loss")
        # Declare the log variables to optimize (param => log(σ^2))
        log_vars = []
        for i in range(num_tasks):
            log_var_i = torch.zeros((1,), requires_grad=True, device=device)
            log_vars.append(log_var_i)
        
        #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        for log_var in log_vars:
            optimizer_params.append(log_var)

    elif loss_method == "automatic_weighting":
        print("Automatic Weighted Loss")
        # Declare the log variables to optimize (param => log(σ^2))
        log_vars = []
        for i in range(num_tasks):
            log_var_i = torch.zeros((1,), requires_grad=True, device=device)
            log_vars.append(log_var_i)
        
        #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        for log_var in log_vars:
            optimizer_params.append(log_var)

    elif loss_method == "revised_uncertainty_weighting":
        print("RUW Loss")
        # Declare the log variables to optimize (param => log(σ^2))
        log_vars = []
        for i in range(num_tasks):
            log_var_i = torch.zeros((1,), requires_grad=True, device=device)
            log_vars.append(log_var_i)
        
        #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        for log_var in log_vars:
            optimizer_params.append(log_var)

    elif loss_method == "restrained_revised_uncertainty_weighting":
        print("RRUW Loss")
        fi = 2
        # Declare the log variables to optimize (param => log(σ^2))
        log_vars = []
        for i in range(num_tasks):
            log_var_i = torch.zeros((1,), requires_grad=True, device=device)
            log_vars.append(log_var_i)
        
        #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        for log_var in log_vars:
            optimizer_params.append(log_var)

    elif loss_method == "dynamic_weight_average":
        print("Dynamic Weight Average Loss")
        
        #optimizer_params = [{'params': model.parameters()}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        
        # Declare variables for dynamic weight averaging
        T = 2 
        K = num_tasks
        fi = 2
        avg_cost = torch.zeros((epochs, num_tasks), dtype=torch.float32)
        lambda_weight = torch.ones((num_tasks, epochs), dtype=torch.float32)

    elif loss_method == "rruw_dwa":
        print("RRUW_DWA Loss")
        # Declare the log variables to optimize (param => log(σ^2))
        log_vars = []
        for i in range(num_tasks):
            log_var_i = torch.zeros((1,), requires_grad=True, device=device)
            # log_var_i = torch.zeros((1,), requires_grad=True, device=rank)
            log_vars.append(log_var_i)
        
        #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
        optimizer_params = []
        for param in model.parameters():
            optimizer_params.append(param)
        for log_var in log_vars:
            optimizer_params.append(log_var)

        # Declare variables for dynamic weight averaging
        T = 2 
        K = num_tasks
        fi = 2
        avg_cost = torch.zeros((epochs, num_tasks), dtype=torch.float32)
        lambda_weight = torch.ones((num_tasks, epochs), dtype=torch.float32)
        # avg_cost = torch.zeros((epochs, num_tasks), dtype=torch.float32, device=rank)
        # lambda_weight = torch.ones((num_tasks, epochs), dtype=torch.float32, device=rank)

    else:
        print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
    
    optimizer = optimizer(optimizer_params, lr=lr)

    lr_scheduler = "ReduceLROnPlateau"
    if lr_scheduler == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, mode='min', factor=0.1, patience=4)
    elif lr_scheduler == "StepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=1000, gamma=0.1)   
    else:
        print("Wrong lr scheduler! Options: ReduceLROnPlateau, StepLR")

    total_model_state = "/models/" + model_state + ".pth"   

    #________________________________ training stats on a csv file ________________________________# 
    train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
    train_header = ['Iteration', 'Epoch', 'Loss']
    with open(train_file_path, 'w', newline='') as csv_train:
        train_writer = csv.writer(csv_train)
        train_writer.writerow(train_header) 
    
    #________________________________ validation stats on a csv file ________________________________#
    val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
    val_header = ['Epoch', 'Task', 'Loss', 'Metric']
    with open(val_file_path, 'w', newline='') as csv_val:
        val_writer = csv.writer(csv_val)
        val_writer.writerow(val_header)
    
    total_train_steps = 1200
    #total_val_steps = 2000
    min_val_loss, model_state_update = np.inf, 0
    early_stopping_counter = 0
    
    loss_per_epoch = []
    
    val_losses, val_metrics = [], []
    loss_per_task_val = [[] for _ in range(0,num_tasks)]
    metric_per_task_val = [[] for _ in range(0,num_tasks)]  
    
    for epoch in range(epochs):
        if loss_method == "dynamic_weight_average" or loss_method == "rruw_dwa":
            index = epoch
            if index == 0 or index == 1:
                lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                wk_t_1_all = []
                sum_exp_wk_t_1 = 0
                for task in range(num_tasks):
                    wk_t_1 = avg_cost[index - 1, task] / avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    wk_t_1_all.append(wk_t_1)
                    sum_exp_wk_t_1 += torch.exp(wk_t_1 / T)
                
                for task in range(num_tasks):
                    #sum_exp_wk_t_1 = sum([torch.exp(wk_t_1_all[i] / T) for i in range(num_tasks)])
                    lambda_weight[task, index] = ( K * torch.exp(wk_t_1_all[task] / T) ) / sum_exp_wk_t_1
        
        print("*"*100)
        print("*****"," "*31,"Train Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*31,"*****")
        print("*"*100)

        mtl_trainloader = iter(mtl_trainloaders[epoch])
        train_loss_per_batch = []
        train_loss_per_batch_per_task = [[] for _ in range(num_tasks)]
        for idx, batch in enumerate(mtl_trainloader):
            model.train()
            optimizer.zero_grad()
            
            # For single processor
            batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}

            # For multi processor
            #batch_in_device = {task_idx: (x.to(rank), y.to(rank)) for task_idx, (x, y) in batch.items()}
            
            task_losses_per_sample = []
            for task, (x, y) in batch_in_device.items():
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=True):
                    out, task = model((x, task))
                    loss_per_task = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                #loss_per_task.mean().backward()
                #task_losses_per_sample.append(loss_per_task.detach()) 
                # task_losses_per_sample.append(loss_per_task.detach().mean()) 
                # train_loss_per_batch_per_task[task].append(loss_per_task.detach().mean().item())
                
                task_losses_per_sample.append(loss_per_task.mean()) 
                loss_per_task.mean().backward()
                train_loss_per_batch_per_task[task].append(loss_per_task.mean())
                

            if loss_method == "average":
                multitask_loss = torch.cat(task_losses_per_sample).mean()
                #multitask_loss = torch.stack(task_losses_per_sample).mean()
                #multitask_loss.backward()

            elif loss_method == "uncertainty_weighting":
                loss_sum = 0
                for task in range(num_tasks):
                    coeff = torch.exp(-2*log_vars[task])
                    const = log_vars[task]
                    task_loss = task_losses_per_sample[task]
                    loss_sum += coeff * task_loss + const

                multitask_loss = loss_sum / num_tasks
                multitask_loss.backward()
                
            elif loss_method == "automatic_weighting":
                loss_sum = 0
                for task in range(num_tasks):
                    loss_sum += 0.5 / (log_vars[task] ** 2) * task_losses_per_sample[task] + torch.log(1 + log_vars[task] ** 2)
                
                multitask_loss = loss_sum / num_tasks
                multitask_loss.backward()
                
            elif loss_method == "revised_uncertainty_weighting":
                loss_sum = 0
                for task in range(num_tasks):
                    coeff = torch.exp(-2*log_vars[task]) 
                    const = torch.log(1 + 2*log_vars[task])
                    task_loss = task_losses_per_sample[task]
                    loss_sum += coeff * task_loss + const

                multitask_loss = loss_sum / num_tasks
                multitask_loss.backward()
                
            elif loss_method == "restrained_revised_uncertainty_weighting":                        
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
                multitask_loss.backward()
                
            elif loss_method == "dynamic_weight_average":
                loss_sum = 0
                for task in range(num_tasks):
                    coeff = lambda_weight[task, epoch]
                    task_loss = task_losses_per_sample[task]
                    loss_sum += coeff * task_loss

                multitask_loss = loss_sum / num_tasks
                multitask_loss.backward()
                
            elif loss_method == "rruw_dwa":
                ###################################################
                ###         Optimized Variable : log(a_i)       ###
                ###################################################
                loss_sum = 0
                for task in range(num_tasks):
                    coeff_1 = lambda_weight[task, epoch]
                    coeff_2 = torch.exp(-2*log_vars[task])
                    coeff = coeff_1 + coeff_2
                    const = torch.log(1 + 2*log_vars[task])
                    task_loss = task_losses_per_sample[task]
                    loss_sum += coeff * task_loss + const
                    
                sum_of_abs_log_vars = 0
                for log_variable in log_vars:
                    sum_of_abs_log_vars += abs(log_variable)
                
                loss_sum = loss_sum + abs(fi - sum_of_abs_log_vars)
                
                multitask_loss = loss_sum / num_tasks
                print(f"Epoch {epoch+1} Iteration {idx} Multitask_Loss: {multitask_loss.item()}")
                #multitask_loss.backward()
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
                # print(f"Epoch {epoch+1} Iteration {idx} Multitask_Loss: {multitask_loss.item()}")
                # multitask_loss.backward()

            else:
                print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa") 
            
            sgd_samples = 1 # so maybe the following is not needed
            task_routing_apply(model, lambda m: m.normalize_weight_gradients(num_tasks, sgd_samples))
            optimizer.step()
            
            train_loss_per_batch.append(multitask_loss.detach().item())         
                        
            if idx % checkpoint == 0 and idx != 0 :
                check_start = idx-checkpoint
                check_end = idx
                check_num = checkpoint
                checkpoint_loss = sum(train_loss_per_batch[check_start:check_end])/check_num                   
                print('Epoch [{}/{}], Step [{}/{}], SGD Loss: {:.4f}'.format(epoch+1, epochs, idx+1, total_train_steps, checkpoint_loss))
                
                train_results_row = [idx+1, epoch+1, checkpoint_loss]
                with open(train_file_path, 'a', newline='') as csv_train:
                    train_writer = csv.writer(csv_train)
                    train_writer.writerow(train_results_row)
                
                if loss_method == "dynamic_weight_average" or loss_method == "rruw_dwa":
                    for task in range(num_tasks):
                        task_loss = sum(train_loss_per_batch_per_task[task][check_start:check_end])/check_num
                        avg_cost[epoch, task] = task_loss.item()
                        print(f"idx {idx} task {task} task_loss {task_loss}")
                        if task_loss <= 0 :
                            print(200*"-")
                            print(200*"~")
                            print(f"Here is the nan value and it is {task_loss}")
                            print(200*"~")
                            print(200*"-")
        
            
        loss_per_epoch.append(sum(train_loss_per_batch)/len(train_loss_per_batch))
        
        print("*"*100)
        print("*****"," "*28,"Validation Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*29,"*****")
        print("*"*100)
        
        model.eval()
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        for idx, batch in enumerate(mtl_valloader):
            batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
            for task, (x, y) in batch_in_device.items():
                with torch.no_grad():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = model((x, task))
                    loss = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        
        val_losses.append(val_loss)
        val_metrics.append(val_metric)
        
        val_results_row = [epoch+1, "ALL", val_loss, val_metric]
        with open(val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,num_tasks):
            loss_per_task_val[i].append(val_loss_per_task[i])
            metric_per_task_val[i].append(val_metric_per_task[i])
            val_results_row = [epoch+1, i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print("Epoch {} Task {} Test loss: {:.4f} Test metric: {:.4f}".format(epoch+1, i, val_loss_per_task[i], val_metric_per_task[i]))
        print(100*'-')
                    
        if val_loss < min_val_loss:
            print(f'Validation Loss Decreased from {min_val_loss:.6f} to {val_loss:.6f}, Saving The Model...')
            min_val_loss = val_loss
            model_state_update+=1
            if model_state!="DONT SAVE":
                # For single processor
                torch.save(model.state_dict(), total_model_state)
                # For multi processor
                #torch.save(model.module.state_dict(), total_model_state) # when DDP
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= early_stopping_cut:
                print("$"*100)
                print("$$$$$"," "*28,"Early stopping at epoch",epoch+1," "*29,"$$$$$")
                print("$"*100)
                break
        
        if lr_scheduler == "ReduceLROnPlateau":
            scheduler.step(val_losses[epoch])

    print("The model updated its state a total of "+str(model_state_update)+" times!")

    return model

###########################################################################################################################################################
###                                       Multitask Model Train Validation Loop with Full Weight Sharing                                        ### end ###
###########################################################################################################################################################


def multitask_model_evaluation(
        model, 
        mtl_testloader,
        loss_fn, 
        metric_fn, 
        num_tasks, 
        csv_results_filename, 
        device
    ):

    eval_file_path = "/training_stats/" + csv_results_filename + '_evaluation.csv'
    eval_header = ['Task', 'Loss', 'Metric']
    with open(eval_file_path, 'w', newline='') as csv_eval:
        eval_writer = csv.writer(csv_eval)
        eval_writer.writerow(eval_header)
    
    eval_losses, eval_metrics, eval_entropies = [], [], []
    loss_per_task_eval = [[] for _ in range(0,num_tasks)]
    metric_per_task_eval = [[] for _ in range(0,num_tasks)]

    model.eval()
    learned_task_routing_apply(model, lambda m: m.maximum_likelihood_routing())

    batches_eval_loss, batches_eval_metric = defaultdict(list), defaultdict(list)
    for idx, batch in enumerate(mtl_testloader):
        batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
        for task, (x, y) in batch_in_device.items():
            with torch.no_grad():
                batch_size, channels, frames, height, width = x.size()
                out, task = model((x, task))
                loss = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                metric = metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                batches_eval_loss[task].append(loss)
                batches_eval_metric[task].append(metric)
                
    eval_loss = torch.cat(sum(batches_eval_loss.values(), [])).mean().item()
    eval_metric = torch.cat(sum(batches_eval_metric.values(), [])).mean().item()
    eval_entropy = model_entropy(model)
    
    eval_losses.append(eval_loss)
    eval_metrics.append(eval_metric)
    eval_entropies.append(eval_entropy)
    
    eval_results_row = [23, eval_loss, eval_metric]
    with open(eval_file_path, 'a', newline='') as csv_eval:
        eval_writer = csv.writer(csv_eval)
        eval_writer.writerow(eval_results_row)
    
    tasks = list(range(len(batches_eval_loss)))
    eval_loss_per_task = [torch.cat(batches_eval_loss[t]).mean().item() for t in tasks]
    eval_metric_per_task = [torch.cat(batches_eval_metric[t]).mean().item() for t in tasks]               
    for i in range(0,num_tasks):
        loss_per_task_eval[i].append(eval_loss_per_task[i])
        metric_per_task_eval[i].append(eval_metric_per_task[i])
        eval_results_row = [i, eval_loss_per_task[i], eval_metric_per_task[i]]
        with open(eval_file_path, 'a', newline='') as csv_eval:
            eval_writer = csv.writer(csv_eval)
            eval_writer.writerow(eval_results_row)
        print("Task {} Test loss: {:.4f} Test metric: {:.4f}".format(i, eval_loss_per_task[i], eval_metric_per_task[i]))
    print(100*'-')
        
    probslist = [p.cpu().tolist() for p in get_routing_probs(model)]
    #self.probslist_val.append(probslist)
    return None


#############################################################################################################################################################
#############################################################################################################################################################
#############################################################################################################################################################

##############################################################################################################################################################
###         Multitask Model Train Validation Loop with Learned Weight Sharing approach with no sophisticated multitask losss calculations        ### start ###
##############################################################################################################################################################


def multitask_model_train_val_loop(
        model, 
        mtl_trainloaders, 
        mtl_valloader, 
        optimizer, 
        loss_fn, 
        metric_fn, 
        num_tasks, 
        nes_samples, 
        nes_lr,  
        sgd_samples, 
        sgd_lr, 
        model_state, 
        csv_results_filename, 
        epochs, 
        checkpoint, 
        early_stopping_cut, 
        device
    ):
    """Multitask learning training and evaluation

    Args:
        model (_type_): _description_
        optimizer (_type_): _description_
        mtl_trainloader (_type_): _description_
        mtl_valloader (_type_): _description_
        mtl_testloader (_type_): _description_
        loss_fn (_type_): _description_
        metric_fn (_type_): _description_
        num_tasks (_type_): _description_
        sgd_samples (_type_): _description_
        sgd_lr (_type_): _description_
        nes_samples (_type_): _description_
        nes_lr (_type_): _description_
        device (_type_): _description_
    """
    model = model.to(device)
    optimizer = optimizer(model.parameters(), lr=sgd_lr)
    
    #######################################
    ### 1st step: initialize a log file ###
    #######################################
    
    total_model_state = "/models/" + model_state + ".pth"   
        
    train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
    train_header = ['Iteration', 'Epoch', 'Type', 'Loss']
    with open(train_file_path, 'w', newline='') as csv_train:
        train_writer = csv.writer(csv_train)
        train_writer.writerow(train_header) 
    
    val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
    val_header = ['Epoch', 'Task', 'Loss', 'Metric']
    with open(val_file_path, 'w', newline='') as csv_val:
        val_writer = csv.writer(csv_val)
        val_writer.writerow(val_header)

    total_train_steps = 2000
    #total_val_steps = 2000
    min_val_loss, model_state_update = np.inf, 0
    early_stopping_counter = 0
    sgd_visualize = False
    nes_loss_per_epoch, sgd_loss_per_epoch = [], []
    sum_nes_loss_per_batch, sum_sgd_loss_per_batch = 0, 0
    len_nes_loss_per_batch, len_sgd_loss_per_batch = 0, 0
    val_losses, val_metrics, val_entropies = [], [], []
    loss_per_task_val = [[] for _ in range(0,num_tasks)]
    metric_per_task_val = [[] for _ in range(0,num_tasks)]    
    for epoch in range(epochs):
        print("*"*100)
        print("*****"," "*31,"Train Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*31,"*****")
        print("*"*100)
        nes_loss_per_batch, sgd_loss_per_batch = [], []
        mtl_trainloader = iter(mtl_trainloaders[epoch])
        for idx, batch in enumerate(mtl_trainloader):
            if( idx % 2 == 0):
                ############################
                ### 2nd step: NES UPDATE ###
                ############################
                sgd_visualize = False
                model.eval()
                learned_task_routing_apply(model, lambda m: m.clear_routing_history())
                batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
                nes_samples_losses = []
                for nes_sample in range(nes_samples):
                    learned_task_routing_apply(model, lambda m: m.sample_routing(record=True))
                    single_sample_loss = []
                    for task, (x, y) in batch_in_device.items():
                        batch_size, channels, frames, height, width = x.size()
                        with torch.set_grad_enabled(mode=False):
                            out, task = model((x, task))
                            loss_per_task = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                        single_sample_loss.append(loss_per_task.detach()) 
                    nes_samples_losses.append(torch.cat(single_sample_loss).mean()) 
                nes_samples_losses = torch.stack(nes_samples_losses)
                descending_ranks = nes_samples_losses.argsort(descending=True).argsort()
                utilities = descending_ranks.to(torch.float32) / (descending_ranks.size(0) - 1) * 2 - 1
                learned_task_routing_apply(model, lambda m: m.update_routing_probs(utilities, nes_lr, p_min=0.001))
                nes_loss_per_batch.append(nes_samples_losses.mean().item())
                sum_nes_loss_per_batch += nes_samples_losses.mean().item()
                len_nes_loss_per_batch += 1
                if idx % checkpoint == 0 and idx != 0:
                    check_start = (idx-checkpoint)//2
                    check_end = idx//2
                    check_num = checkpoint//2
                    checkpoint_loss = sum(nes_loss_per_batch[check_start:check_end])/check_num
                    print ('Epoch [{}/{}], Step [{}/{}], NES Loss: {:.4f}'.format(epoch+1, epochs, idx+1, total_train_steps, checkpoint_loss))
                    train_results_row = [idx+1, epoch+1, 'NES', checkpoint_loss]
                    with open(train_file_path, 'a', newline='') as csv_train:
                        train_writer = csv.writer(csv_train)
                        train_writer.writerow(train_results_row)
                    sgd_visualize = True
       
            if( idx % 2 != 0):
                ############################
                ### 3rd step: SGD UPDATE ###
                ############################
                optimizer.zero_grad()
                model.train()
                learned_task_routing_apply(model, lambda m: m.clear_routing_history())
                batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
                sgd_samples_losses = []
                for sgd_sample in range(sgd_samples):
                    learned_task_routing_apply(model, lambda m: m.sample_routing(record=True))
                    single_sample_loss = []
                    for task, (x, y) in batch_in_device.items():
                        batch_size, channels, frames, height, width = x.size()
                        with torch.set_grad_enabled(mode=True):
                            out, task = model((x, task))
                            loss_per_task = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                        loss_per_task.mean().backward()
                        single_sample_loss.append(loss_per_task.detach()) 
                    sgd_samples_losses.append(torch.cat(single_sample_loss).mean()) 
                task_routing_apply(model, lambda m: m.normalize_weight_gradients(num_tasks, sgd_samples))
                optimizer.step()
                sgd_samples_losses = torch.stack(sgd_samples_losses)
                sgd_loss_per_batch.append(sgd_samples_losses.mean().item())
                sum_sgd_loss_per_batch += sgd_samples_losses.mean().item()
                len_sgd_loss_per_batch += 1
                if sgd_visualize:
                    check_start = (idx-1-checkpoint)//2
                    check_end = (idx-1)//2
                    check_num = checkpoint//2
                    checkpoint_loss = sum(sgd_loss_per_batch[check_start:check_end])/check_num                   
                    print('Epoch [{}/{}], Step [{}/{}], SGD Loss: {:.4f}'.format(epoch+1, epochs, idx+1, total_train_steps, checkpoint_loss))
                    train_results_row = [idx+1, epoch+1, 'SGD', checkpoint_loss]
                    with open(train_file_path, 'a', newline='') as csv_train:
                        train_writer = csv.writer(csv_train)
                        train_writer.writerow(train_results_row)

        nes_loss_per_epoch.append(sum_nes_loss_per_batch/len_nes_loss_per_batch)
        sgd_loss_per_epoch.append(sum_sgd_loss_per_batch/len_sgd_loss_per_batch)

        #######################################
        ### 3rd step: Validation Evaluation ###
        #######################################
        print("*"*100)
        print("*****"," "*28,"Validation Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*29,"*****")
        print("*"*100)
        
        model.eval()
        
        learned_task_routing_apply(model, lambda m: m.maximum_likelihood_routing())
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        
        val_loss_to_check, metric_to_check = [], []
        
        for idx, batch in enumerate(mtl_valloader):
            batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
            for task, (x, y) in batch_in_device.items():
                with torch.no_grad():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = model((x, task))
                    loss = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)
                    
        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        val_entropy = model_entropy(model)

        val_losses.append(val_loss)
        val_metrics.append(val_metric)
        val_entropies.append(val_entropy)
        
        val_results_row = [epoch+1, 23, val_loss, val_metric]
        with open(val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)

        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,num_tasks):
            loss_per_task_val[i].append(val_loss_per_task[i])
            metric_per_task_val[i].append(val_metric_per_task[i])
            val_results_row = [epoch+1, i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print("Epoch {} Task {} Test loss: {:.4f} Test metric: {:.4f}".format(epoch+1, i, val_loss_per_task[i], val_metric_per_task[i]))
        print(100*'-')
         
        probslist = [p.cpu().tolist() for p in get_routing_probs(model)]
        
        if val_loss < min_val_loss:
            print(f'Validation Loss Decreased from {min_val_loss:.6f} to {val_loss:.6f}, Saving The Model...')
            min_val_loss = val_loss
            model_state_update+=1
            if model_state!="DONT SAVE":
                torch.save(model.state_dict(), total_model_state)
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= early_stopping_cut:
                print("$"*100)
                print("$$$$$"," "*28,"Early stopping at epoch",epoch+1," "*29,"$$$$$")
                print("$"*100)
                break
                           
    print("The model updated its state a total of "+str(model_state_update)+" times!")
    return model, nes_loss_per_epoch, sgd_loss_per_epoch  

############################################################################################################################################################
###         Multitask Model Train Validation Loop with Learned Weight Sharing approach with no sophisticated multitask losss calculations        ### end ###
############################################################################################################################################################



############################################################################################################################################################
############################################################################################################################################################

# def multitask_model_train_val_loop(
#         model, 
#         mtl_trainloaders, 
#         mtl_valloader, 
#         optimizer, 
#         loss_fn, 
#         loss_method,
#         metric_fn, 
#         num_tasks, 
#         nes_samples, 
#         nes_lr,  
#         sgd_samples, 
#         sgd_lr, 
#         model_state, 
#         csv_results_filename, 
#         epochs, 
#         checkpoint, 
#         early_stopping_cut, 
#         device
#     ):
#     """Multitask learning training and evaluation

#     Args:
#         model (_type_): _description_
#         optimizer (_type_): _description_
#         mtl_trainloader (_type_): _description_
#         mtl_valloader (_type_): _description_
#         mtl_testloader (_type_): _description_
#         loss_fn (_type_): _description_
#         metric_fn (_type_): _description_
#         num_tasks (_type_): _description_
#         sgd_samples (_type_): _description_
#         sgd_lr (_type_): _description_
#         nes_samples (_type_): _description_
#         nes_lr (_type_): _description_
#         device (_type_): _description_
#     """

#     model = model.to(device)
    
#     if loss_method == "average":
#         print("Average Loss")
#         optimizer_params = [{'params': model.parameters()}]
#     elif loss_method == "uncertainty":
#         print("Uncertainty Loss")
#         # Declare the log variables to optimize (param => log(σ^2))
#         log_vars = []
#         for i in range(num_tasks):
#             log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#             log_vars.append(log_var_i)
#         optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
#     elif loss_method == "automatic_weighted_loss":
#         print("Automatic Weighted Loss")
#         # Declare the log variables to optimize (param => log(σ^2))
#         log_vars = []
#         for i in range(num_tasks):
#             log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#             log_vars.append(log_var_i)
#         optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
#     elif loss_method == "rruw":
#         print("RRUW Loss")
#         # Declare the log variables to optimize (param => log(σ^2))
#         log_vars = []
#         for i in range(num_tasks):
#             log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#             log_vars.append(log_var_i)
#         optimizer_params = [{'params': model.parameters()}, {'params': log_vars}] 
#     elif loss_method == "dwa":
#         print("Dynamic Weight Average Loss")
#         optimizer_params = [{'params': model.parameters()}]
#     elif loss_method == "rruw_dwa":
#         print("RRUW_DWA Loss")
#         # Declare the log variables to optimize (param => log(σ^2))
#         log_vars = []
#         for i in range(num_tasks):
#             log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#             log_vars.append(log_var_i)
#         optimizer_params = [{'params': model.parameters()}, {'params': log_vars}] 
#     else:
#         print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")
#         multitask_loss = None      

#     optimizer = optimizer(optimizer_params, lr=sgd_lr)

#     if loss_method == "dynamic_weight_average" or loss_method == "rruw_dwa":
#         # Declare variables for dynamic weight averaging
#         T = 2 
#         K = num_tasks
#         fi = 2
#         nes_avg_cost = torch.zeros((epochs, num_tasks), dtype=torch.float32, device=device)
#         nes_lambda_weight = torch.ones((num_tasks, epochs), dtype=torch.float32, device=device)
#         sgd_avg_cost = torch.zeros((epochs, num_tasks), dtype=torch.float32, device=device)
#         sgd_lambda_weight = torch.ones((num_tasks, epochs), dtype=torch.float32, device=device)
    

#     #######################################
#     ### 1st step: initialize a csv file ###
#     #######################################
    
#     total_model_state = "/models/" + model_state + ".pth"   

#     #________________________________ training stats on a csv file ________________________________# 
#     train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
#     train_header = ['Iteration', 'Epoch', 'Type', 'Loss']
#     with open(train_file_path, 'w', newline='') as csv_train:
#         train_writer = csv.writer(csv_train)
#         train_writer.writerow(train_header) 
    
#     #________________________________ validation stats on a csv file ________________________________#
#     val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
#     val_header = ['Epoch', 'Task', 'Loss', 'Metric']
#     with open(val_file_path, 'w', newline='') as csv_val:
#         val_writer = csv.writer(csv_val)
#         val_writer.writerow(val_header)

#     #________________________________ log vars stats on a csv file ________________________________#
#     log_vars_file_path = "/dumps/" + csv_results_filename + '_logvars_opt.csv'
#     log_vars_header = ['Iteration', 'Epoch', 'Type', 'Log Var ID', 'Weight', 'Loss']
#     with open(log_vars_file_path, 'w', newline='') as csv_log_vars:
#         log_vars_writer = csv.writer(csv_log_vars)
#         log_vars_writer.writerow(log_vars_header) 
    
#     #________________________________ valid log vars stats on a csv file ________________________________#
#     log_vars_file_path_valid = "/dumps/" + csv_results_filename + '_logvars_opt_valid.csv'
#     log_vars_header_valid = ['Iteration', 'Epoch', 'Type', 'Log Var ID', 'Weight', 'Loss']
#     with open(log_vars_file_path_valid, 'w', newline='') as csv_log_vars_valid:
#         log_vars_writer_valid = csv.writer(csv_log_vars_valid)
#         log_vars_writer_valid.writerow(log_vars_header_valid) 

#     total_train_steps = 2000
#     #total_val_steps = 2000
#     min_val_loss, model_state_update = np.inf, 0
#     early_stopping_counter = 0
#     sgd_visualize = False
    
#     nes_loss_per_epoch, sgd_loss_per_epoch = [], []
#     sum_nes_loss_per_batch, sum_sgd_loss_per_batch = 0, 0
#     len_nes_loss_per_batch, len_sgd_loss_per_batch = 0, 0
    
#     # track the losses per task to update avg_cost
#     nes_losses_per_tasks_per_epoch = [[] for _ in range(0,num_tasks)]
#     sgd_losses_per_tasks_per_epoch = [[] for _ in range(0,num_tasks)]
    
#     val_losses, val_metrics, val_entropies = [], [], []
#     loss_per_task_val = [[] for _ in range(0,num_tasks)]
#     metric_per_task_val = [[] for _ in range(0,num_tasks)]  
    
#     for epoch in range(epochs):

#         #_______________________ DYNAMIC WEIGHT AVERAGING ____________________________start#
#         if loss_method == "dynamic_weight_average" or loss_method == "rruw_dwa":
#             index = epoch
#             if index == 0 or index == 1:
#                 nes_lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
#                 sgd_lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
#             else:
#                 nes_wk_t_1_all, sgd_wk_t_1_all = [], []
#                 nes_sum_exp_wk_t_1, sgd_sum_exp_wk_t_1 = 0, 0
#                 for task in range(num_tasks):
#                     nes_wk_t_1 = nes_avg_cost[index - 1, task] / nes_avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
#                     nes_wk_t_1_all.append(nes_wk_t_1)
#                     nes_sum_exp_wk_t_1 += torch.exp(nes_wk_t_1 / T)
#                     sgd_wk_t_1 = sgd_avg_cost[index - 1, task] / sgd_avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
#                     sgd_wk_t_1_all.append(sgd_wk_t_1)
#                     sgd_sum_exp_wk_t_1 += torch.exp(sgd_wk_t_1 / T)
                
#                 for task in range(num_tasks):
#                     #sum_exp_wk_t_1 = sum([torch.exp(wk_t_1_all[i] / T) for i in range(num_tasks)])
#                     nes_lambda_weight[task, index] = K * torch.exp(nes_wk_t_1_all[task] / T) / nes_sum_exp_wk_t_1
#                     sgd_lambda_weight[task, index] = K * torch.exp(sgd_wk_t_1_all[task] / T) / sgd_sum_exp_wk_t_1
        
#         #_______________________ DYNAMIC WEIGHT AVERAGING ______________________________end#

#         print("*"*100)
#         print("*****"," "*31,"Train Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*31,"*****")
#         print("*"*100)
#         nes_loss_per_batch, sgd_loss_per_batch = [], []
        
#         # track the losses per task to update avg_cost
#         nes_losses_per_tasks_per_batch = [[] for _ in range(0,num_tasks)]
#         sgd_losses_per_tasks_per_batch = [[] for _ in range(0,num_tasks)]
        
#         mtl_trainloader = iter(mtl_trainloaders[epoch])
#         for idx, batch in enumerate(mtl_trainloader):
#             if( idx % 2 == 0):
#                 ############################
#                 ### 2nd step: NES UPDATE ###
#                 ############################
#                 sgd_visualize = False
#                 model.eval()
#                 learned_task_routing_apply(model, lambda m: m.clear_routing_history())
                
#                 batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
                
#                 nes_losses_per_tasks_per_nes_sample = [[] for _ in range(0,num_tasks)]
#                 nes_samples_losses = []
#                 for nes_sample in range(nes_samples):
#                     learned_task_routing_apply(model, lambda m: m.sample_routing(record=True))
#                     nes_sample_losses_per_task = []
#                     for task, (x, y) in batch_in_device.items():
#                         batch_size, channels, frames, height, width = x.size()
#                         with torch.set_grad_enabled(mode=False):
#                             out, task = model((x, task))
#                             nes_sample_loss_per_task = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(dim=1)
#                         nes_losses_per_tasks_per_nes_sample[task].append(nes_sample_loss_per_task.detach().mean().item())
#                         nes_sample_losses_per_task.append(nes_sample_loss_per_task.detach()) 

#                     if loss_method == "average":
#                         torch.cat(sample_losses).mean()


#                     #_____________________ Loss Update _________________#start#
#                     sum_of_log_vars = 0
#                     for task in range(num_tasks):
#                         sum_of_log_vars += abs(log_vars[task])
#                     sum_of_log_vars = sum_of_log_vars / 2

#                     rruw_dwa_loss = 0
#                     for task in range(num_tasks):
#                         precission = torch.exp(-log_vars[task])
#                         loss_coeff = lambda_weight[task, epoch] + precission
#                         log_var_multiplier_prev = torch.log(1 + log_vars[task])
#                         log_var_multiplier = torch.log(1 + log_vars[task])
#                         fi_constant = abs(fi - sum_of_log_vars)
#                     rruw_dwa_loss += (loss_coeff * nes_sample_losses_per_task[task])+ log_var_multiplier + fi_constant
#                     rruw_dwa_loss_mean = torch.mean(rruw_dwa_loss)
#                     rruw_dwa_loss_mean = rruw_dwa_loss_mean.requires_grad_(True)
#                     nes_samples_losses.append(rruw_dwa_loss_mean)

#                     for log_var_id, log_var in enumerate(log_vars):
#                         log_vars_header = [idx, epoch, 'NES', log_var_id, log_var.item(), rruw_dwa_loss_mean.item()]
#                         with open(log_vars_file_path, 'a', newline='') as csv_log_vars:
#                             log_vars_writer = csv.writer(csv_log_vars)
#                             log_vars_writer.writerow(log_vars_header) 
#                     #_____________________ Loss Update _________________#end#

#                 if loss_method == "dynamic_weight_average" or loss_method == "rruw_dwa":                 
#                     for task in range(num_tasks):
#                         nes_losses_per_tasks_per_batch[task].append(np.mean(nes_losses_per_tasks_per_nes_sample[task]))
            
#                 nes_samples_losses_stacked = torch.stack(nes_samples_losses)
                
#                 descending_ranks = nes_samples_losses_stacked.argsort(descending=True).argsort()
#                 utilities = descending_ranks.to(torch.float32) / (descending_ranks.size(0) - 1) * 2 - 1
#                 learned_task_routing_apply(model, lambda m: m.update_routing_probs(utilities, nes_lr, p_min=0.001))
                
#                 nes_loss_per_batch.append(nes_samples_losses_stacked.mean().item())
#                 sum_nes_loss_per_batch += nes_samples_losses_stacked.mean().item()
#                 len_nes_loss_per_batch += 1
#                 if idx % checkpoint == 0 and idx != 0:
#                     check_start = (idx-checkpoint)//2
#                     check_end = idx//2
#                     check_num = checkpoint//2
#                     checkpoint_loss = sum(nes_loss_per_batch[check_start:check_end])/check_num
#                     print ('Epoch [{}/{}], Step [{}/{}], NES Loss: {:.4f}'.format(epoch+1, epochs, idx+1, total_train_steps, checkpoint_loss))
#                     train_results_row = [idx+1, epoch+1, 'NES', checkpoint_loss]
#                     with open(train_file_path, 'a', newline='') as csv_train:
#                         train_writer = csv.writer(csv_train)
#                         train_writer.writerow(train_results_row)
#                     sgd_visualize = True
#                     # #TODO: bale to sto print
#                     # for task in range(num_tasks):
#                     #     nes_task_loss = sum(nes_losses_per_tasks_per_batch[task][check_start:check_end])/check_num
#                     for task in range(num_tasks):
#                         nes_task_loss = sum(nes_losses_per_tasks_per_batch[task][check_start:check_end])/check_num
#                         nes_avg_cost[epoch, task] = nes_task_loss
       
#             if( idx % 2 != 0):
#                 ############################
#                 ### 3rd step: SGD UPDATE ###
#                 ############################
#                 optimizer.zero_grad()
#                 model.train()
#                 learned_task_routing_apply(model, lambda m: m.clear_routing_history())                    
                
#                 batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
                
#                 sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,num_tasks)]
#                 sgd_samples_losses = []
#                 for sgd_sample in range(sgd_samples):
#                     learned_task_routing_apply(model, lambda m: m.sample_routing(record=True))
#                     sgd_sample_losses_per_task = []
#                     for task, (x, y) in batch_in_device.items():
#                         batch_size, channels, frames, height, width = x.size()
#                         with torch.set_grad_enabled(mode=True):
#                             out, task = model((x, task))
#                             sgd_loss_per_task = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
#                         sgd_losses_per_tasks_per_sgd_sample[task].append(sgd_loss_per_task.detach().mean().item())
#                         #TODO: Should i keep it ?? Backward for each task for each SGD sample
#                         sgd_loss_per_task.mean().backward()
#                         sgd_sample_losses_per_task.append(sgd_loss_per_task.detach()) # .detach() because error occurs when you're trying to modify a tensor that requires gradients 
                    
#                     # #_________________ multi-task loss calculation function _________________#start#
#                     # # calculate the multitask loss for each SGD sample
#                     # sgd_multitask_loss = multitask_loss_calculation(
#                     #     loss_method="automatic_weighted_loss", 
#                     #     sample_losses=sgd_sample_losses_per_task, 
#                     #     log_variables=log_vars
#                     # )
#                     # sgd_samples_losses.append(sgd_multitask_loss)
#                     # #_________________ multi-task loss calculation function _________________#end#
                    
                                   
#                     #_____________________ Loss Update _________________#start#
#                     sum_of_log_vars = 0
#                     for task in range(num_tasks):
#                         sum_of_log_vars += abs(log_vars[task])
#                     sum_of_log_vars = sum_of_log_vars / 2

#                     rruw_dwa_loss = 0
#                     for task in range(num_tasks):
#                         print(150*"-")
#                         precission = torch.exp(-log_vars[task])
#                         print(f"precission {precission.item()}")
#                         loss_coeff = lambda_weight[task, epoch] + precission
#                         print(f"loss_coeff {loss_coeff.item()}")
#                         log_var_multiplier_prev = torch.log(1 + log_vars[task])
#                         print(f"log_var_multiplier_prev {log_var_multiplier_prev.item()}")
#                         #log_var_multiplier = torch.log(1 + abs(log_vars[task]))
#                         log_var_multiplier = torch.log(1 + log_vars[task])
#                         print(f"log_var_multiplier {log_var_multiplier.item()}")
#                         fi_constant = abs(fi - sum_of_log_vars)
#                         print(f"fi_constant {fi_constant.item()}")
#                         rruw_dwa_loss += (loss_coeff * sgd_sample_losses_per_task[task])+ log_var_multiplier + fi_constant
#                     rruw_dwa_loss_mean = torch.mean(rruw_dwa_loss)
#                     rruw_dwa_loss_mean = rruw_dwa_loss_mean.requires_grad_(True)
#                     sgd_samples_losses.append(rruw_dwa_loss_mean)

#                     print(f"idx {idx} epoch {epoch}")
#                     print("RRUW_DWA_LOSS: ", rruw_dwa_loss_mean.item())
#                     #rruw_dwa_loss_mean.backward()
#                     print("RRUW_DWA_LOSS backward: ", rruw_dwa_loss_mean.item())
#                     print(150*"-")

#                     for log_var_id, log_var in enumerate(log_vars):
#                         log_vars_header = [idx, epoch, 'SGD', log_var_id, log_var.item(), rruw_dwa_loss_mean.item()]
#                         with open(log_vars_file_path, 'a', newline='') as csv_log_vars:
#                             log_vars_writer = csv.writer(csv_log_vars)
#                             log_vars_writer.writerow(log_vars_header) 
#                     #_____________________ Loss Update _________________#end#

#                 for task in range(num_tasks):
#                     sgd_losses_per_tasks_per_batch[task].append(np.mean(sgd_losses_per_tasks_per_sgd_sample[task]))
                
                
#                 task_routing_apply(model, lambda m: m.normalize_weight_gradients(num_tasks, sgd_samples))
#                 optimizer.step()
#                 sgd_samples_losses_stacked = torch.stack(sgd_samples_losses)                
                
#                 sgd_loss_per_batch.append(sgd_samples_losses_stacked.mean().item())         
#                 sum_sgd_loss_per_batch += sgd_samples_losses_stacked.mean().item()          
#                 len_sgd_loss_per_batch += 1
#                 if sgd_visualize:
#                     check_start = (idx-1-checkpoint)//2
#                     check_end = (idx-1)//2
#                     check_num = checkpoint//2
#                     checkpoint_loss = sum(sgd_loss_per_batch[check_start:check_end])/check_num                   
#                     print('Epoch [{}/{}], Step [{}/{}], SGD Loss: {:.4f}'.format(epoch+1, epochs, idx+1, total_train_steps, checkpoint_loss))
#                     train_results_row = [idx+1, epoch+1, 'SGD', checkpoint_loss]
#                     with open(train_file_path, 'a', newline='') as csv_train:
#                         train_writer = csv.writer(csv_train)
#                         train_writer.writerow(train_results_row)
#                     for task in range(num_tasks):
#                         sgd_task_loss = sum(sgd_losses_per_tasks_per_batch[task][check_start:check_end])/check_num
#                         sgd_avg_cost[epoch, task] = sgd_task_loss

#         nes_loss_per_epoch.append(sum_nes_loss_per_batch/len_nes_loss_per_batch)
#         sgd_loss_per_epoch.append(sum_sgd_loss_per_batch/len_sgd_loss_per_batch)

#         for task in range(num_tasks):
#             nes_losses_per_tasks_per_epoch[task].append(np.mean(nes_losses_per_tasks_per_batch[task]))
#             sgd_losses_per_tasks_per_epoch[task].append(np.mean(sgd_losses_per_tasks_per_batch[task]))

#         #######################################
#         ### 3rd step: Validation Evaluation ###
#         #######################################
#         print("*"*100)
#         print("*****"," "*28,"Validation Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*29,"*****")
#         print("*"*100)
        
#         model.eval()
#         learned_task_routing_apply(model, lambda m: m.maximum_likelihood_routing())
        
#         batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
#         for idx, batch in enumerate(mtl_valloader):
#             batch_in_device = {task_idx: (x.to(device), y.to(device)) for task_idx, (x, y) in batch.items()}
#             for task, (x, y) in batch_in_device.items():
#                 with torch.no_grad():
#                     batch_size, channels, frames, height, width = x.size()
#                     out, task = model((x, task))
#                     loss = loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
#                     metric = metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
#                     batches_val_loss[task].append(loss)
#                     batches_val_metric[task].append(metric)

#         val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
#         val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
#         val_entropy = model_entropy(model)
        
#         val_losses.append(val_loss)
#         val_metrics.append(val_metric)
#         val_entropies.append(val_entropy)
        
#         val_results_row = [epoch+1, 23, val_loss, val_metric]
#         with open(val_file_path, 'a', newline='') as csv_val:
#             val_writer = csv.writer(csv_val)
#             val_writer.writerow(val_results_row)
        
#         tasks = list(range(len(batches_val_loss)))
#         val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
#         val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
#         for i in range(0,num_tasks):
#             loss_per_task_val[i].append(val_loss_per_task[i])
#             metric_per_task_val[i].append(val_metric_per_task[i])
#             val_results_row = [epoch+1, i, val_loss_per_task[i], val_metric_per_task[i]]
#             with open(val_file_path, 'a', newline='') as csv_val:
#                 val_writer = csv.writer(csv_val)
#                 val_writer.writerow(val_results_row)
#             print("Epoch {} Task {} Test loss: {:.4f} Test metric: {:.4f}".format(epoch+1, i, val_loss_per_task[i], val_metric_per_task[i]))
#         print(100*'-')
         
#         probslist = [p.cpu().tolist() for p in get_routing_probs(model)]
#         #self.probslist_val.append(probslist)
        
#         if val_loss < min_val_loss:
#             print(f'Validation Loss Decreased from {min_val_loss:.6f} to {val_loss:.6f}, Saving The Model...')
#             min_val_loss = val_loss
#             model_state_update+=1
#             if model_state!="DONT SAVE":
#                 torch.save(model.state_dict(), total_model_state)
#             early_stopping_counter = 0
#         else:
#             early_stopping_counter += 1
#             if early_stopping_counter >= early_stopping_cut:
#                 print("$"*100)
#                 print("$$$$$"," "*28,"Early stopping at epoch",epoch+1," "*29,"$$$$$")
#                 print("$"*100)
#                 break

#     print("The model updated its state a total of "+str(model_state_update)+" times!")
#     return model, nes_loss_per_epoch, sgd_loss_per_epoch