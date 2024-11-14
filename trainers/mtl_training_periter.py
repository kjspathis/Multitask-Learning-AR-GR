from collections import defaultdict
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from typing import List
from tqdm import tqdm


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

# Using uncerts to weight each PDE loss function
class UncertaintyWeightedLoss(nn.Module):
    """automatically weighted multi-task loss

    Params：
        num: int，the number of loss
        x: multi-task loss
    Examples：
        loss1=1
        loss2=2
        awl = UncertaintyWeightedLoss(2)
        loss_sum = awl(loss1, loss2)
    """
    def __init__(self, num=2):
        super(UncertaintyWeightedLoss, self).__init__()
        params = torch.ones(num, requires_grad=True)
        self.params = torch.nn.Parameter(params)

    def forward(self, *x):
        loss_sum = []
        for i, loss in enumerate(x):
            loss_sum.append(0.5 / (self.params[i] ** 2) * loss + torch.log(1 + self.params[i] ** 2))
        return loss_sum

def get_average_loss(task_losses_per_sample: List[float]):
    multitask_loss = torch.cat(task_losses_per_sample).mean()
    return multitask_loss

def get_uncertainty_weighting(num_tasks: int, task_losses_per_sample: List[torch.Tensor], log_vars: List[torch.Tensor]):
    loss_sum = 0
    for task in range(num_tasks):
        coeff = torch.exp(-2*log_vars[task])
        const = log_vars[task]
        task_loss = task_losses_per_sample[task]
        loss_sum += coeff * task_loss + const
    multitask_loss = loss_sum / num_tasks
    return multitask_loss

def get_automatic_weighting(num_tasks: int, task_losses_per_sample: List[torch.Tensor], log_vars: List[torch.Tensor]):
    loss_sum = 0
    for task in range(num_tasks):
        loss_sum += 0.5 / (log_vars[task] ** 2) * task_losses_per_sample[task] + torch.log(1 + log_vars[task] ** 2)
    multitask_loss = loss_sum / num_tasks
    return multitask_loss

def get_revised_uncertainty_weighting(num_tasks: int, task_losses_per_sample: List[torch.Tensor], log_vars: List[torch.Tensor]):
    loss_sum = 0
    for task in range(num_tasks):
        coeff = torch.exp(-2*log_vars[task]) 
        const = torch.log(1 + 2*log_vars[task])
        task_loss = task_losses_per_sample[task]
        loss_sum += coeff * task_loss + const
    multitask_loss = loss_sum / num_tasks
    return multitask_loss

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

def get_dynamic_weight_average(num_tasks: int, task_losses_per_sample: List[torch.Tensor], lambda_weight: torch.Tensor, dwa_step: int):
    loss_sum = 0
    for task in range(num_tasks):
        coeff = lambda_weight[task, dwa_step]
        task_loss = task_losses_per_sample[task]
        loss_sum += coeff * task_loss
    multitask_loss = loss_sum / num_tasks
    return multitask_loss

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

################################################################################################################################################################
###                                                Different Methods for Multitask Loss Calculation                                                  ### end ###
################################################################################################################################################################

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing                                            ### start ###
################################################################################################################################################################

class TrainerMTLFullCustom:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_testloader, 
            optimizer, 
            loss_fn, 
            loss_method,
            metric_fn, 
            num_tasks,
            lr, 
            model_state, 
            csv_results_filename, 
            iterations, 
            checkpoint,
            device
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_testloader = mtl_testloader

        # Initialize loss and metric functions
        self.lr = lr
        self.loss_fn = loss_fn
        self.loss_method = loss_method
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.train_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0

        # Pass model to device
        self.model = model.to(device)

        # Initialize the loss and optimizer
        self.dwa_steps = (iterations // (50*checkpoint))
        self.dwa_step = 0
        self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
        self.optimizer = optimizer(optimizer_params, lr=lr)

        if dwa_variables is not None:
            self.T = dwa_variables["T"]
            self.K = dwa_variables["K"]
            self.fi = dwa_variables["fi"]
            self.avg_cost = dwa_variables["avg_cost"]
            self.lambda_weight = dwa_variables["lambda_weight"]
    
        self.total_model_state = "/models/" + model_state + ".pth"   

        # Initialize the csv files to save the training and validation stats
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Task', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

    def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
        if loss_method == "average":
            print("Average Loss")
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            dwa_variables = None

        elif loss_method == "uncertainty_weighting":
            print("Uncertainty Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "automatic_weighting":
            print("Automatic Weighted Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "revised_uncertainty_weighting":
            print("RUW Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "restrained_revised_uncertainty_weighting":
            print("RRUW Loss")
            fi = 2
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "dynamic_weight_average":
            log_vars = None
            print("Dynamic Weight Average Loss")
            
            #optimizer_params = [{'params': model.parameters()}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        elif loss_method == "rruw_dwa":
            print("RRUW_DWA Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)

            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        else:
            print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
        return log_vars, optimizer_params, dwa_variables
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                            Dynamic Weight Average Update Parameters                                            ###
        ######################################################################################################################
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            index = self.dwa_step
            if index == 0 or index == 1:
                self.lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                wk_t_1_all = []
                sum_exp_wk_t_1 = 0
                for task in range(self.num_tasks):
                    wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    wk_t_1_all.append(wk_t_1)
                    sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
                
                for task in range(self.num_tasks):
                    self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        
        ######################################################################################################################
        ###                                          Training Method                                                       ###
        ######################################################################################################################
        self.model.train()                   
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}

        self.optimizer.zero_grad()
                
        sample_losses_per_task = []
        for task, (x, y) in batch_in_device.items():
            out, task = self.model((x, task))
            sample_loss_per_task = self.loss_fn(out, y)
            sample_losses_per_task.append(sample_loss_per_task)
            self.sgd_losses_per_tasks_per_sgd_sample[task].append(sample_loss_per_task)
        
        multitask_loss = get_multitask_loss(
            loss_method=self.loss_method, 
            num_tasks=self.num_tasks, 
            task_losses_per_sample=sample_losses_per_task, 
            log_vars=self.log_vars, 
            lambda_weight=self.lambda_weight, 
            dwa_step=self.dwa_step, 
            fi=self.fi
        )

        self.train_losses_periter.append(multitask_loss.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                task_i_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                task_i_loss = ((task_i_sum.item())/check_num)
                print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
            print(150*"-")
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    task_loss = ((task_loss_sum.item())/check_num)
                    self.avg_cost[self.dwa_step, task] = task_loss
        
        multitask_loss.backward()
        self.optimizer.step() 
        
        return None
        

    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

        #TODO: DATE 1001 : Decide wether to update dwa step here or in each checkpoint?
        self.dwa_step += 1
        
        self.model.eval()

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_testloader):
                assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
                assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
                task = list(batch.keys())[0]
                inputs, labels = list(batch.values())[0]
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                out, task = self.model((inputs, task))
                task_loss = self.loss_fn(out, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(out.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
       
        val_results_row = [iteration+1, "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Iteration {iteration+1}, Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = [iteration+1, task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1}, Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')

        self.val_losses.append(total_loss)

        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        self.val_metrics.append(accuracy)
        if self.val_metrics[self.val_counter] > self.max_val_acc:
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
            self.max_val_acc = self.val_metrics[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)
        return None

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing                                              ### end ###
################################################################################################################################################################

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing TVT                                        ### start ###
################################################################################################################################################################

class TrainerMTLFullCustomTVT:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_validloader,
            mtl_testloader, 
            optimizer, 
            loss_fn, 
            loss_method,
            metric_fn, 
            num_tasks,
            lr, 
            model_state, 
            csv_results_filename, 
            iterations, 
            checkpoint,
            device,
            in_media_train=False,
            pretrained_model_path=None
        ) -> None:
        
        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_validloader = mtl_validloader
        self.mtl_testloader = mtl_testloader
        
        # Initialize loss and metric functions
        self.lr = lr
        self.loss_fn = loss_fn
        self.loss_method = loss_method
        self.metric_fn = metric_fn
         
        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint
         
        # Define dependecies for dwa update
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]
         
        # Define lists to track training 
        self.train_losses_periter = []
        self.valid_losses_periter = []
         
        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0
         
        # Pass model to device
        if in_media_train:
            self.model = model
            model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            self.model.load_state_dict(model_checkpoint)
            self.model = self.model.to(device)
        else:
            self.model = model.to(device)

        # Initialize the loss and optimizer
        self.dwa_steps = (iterations // (50*checkpoint))
        self.dwa_step = 0
        self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
        self.optimizer = optimizer(optimizer_params, lr=lr)

        if dwa_variables is not None:
            self.T = dwa_variables["T"]
            self.K = dwa_variables["K"]
            self.fi = dwa_variables["fi"]
            self.avg_cost = dwa_variables["avg_cost"]
            self.lambda_weight = dwa_variables["lambda_weight"]
    
        self.total_model_state = "/models/" + model_state + ".pth"   

        # Initialize the csv files to save the training and validation stats
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Task', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

    def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
        if loss_method == "average":
            print("Average Loss")
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            dwa_variables = None

        elif loss_method == "uncertainty_weighting":
            print("Uncertainty Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "automatic_weighting":
            print("Automatic Weighted Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "revised_uncertainty_weighting":
            print("RUW Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "restrained_revised_uncertainty_weighting":
            print("RRUW Loss")
            fi = 2
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "dynamic_weight_average":
            log_vars = None
            print("Dynamic Weight Average Loss")
            
            #optimizer_params = [{'params': model.parameters()}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        elif loss_method == "rruw_dwa":
            print("RRUW_DWA Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)

            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        else:
            print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
        return log_vars, optimizer_params, dwa_variables
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                            Dynamic Weight Average Update Parameters                                            ###
        ######################################################################################################################
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            index = self.dwa_step
            if index == 0 or index == 1:
                self.lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                wk_t_1_all = []
                sum_exp_wk_t_1 = 0
                for task in range(self.num_tasks):
                    wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    wk_t_1_all.append(wk_t_1)
                    sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
                
                for task in range(self.num_tasks):
                    self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        
        ######################################################################################################################
        ###                                          Training Method                                                       ###
        ######################################################################################################################
        self.model.train()                   
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}

        self.optimizer.zero_grad()
                
        sample_losses_per_task = []
        for task, (x, y) in batch_in_device.items():
            out, task = self.model((x, task))
            sample_loss_per_task = self.loss_fn(out, y)
            sample_losses_per_task.append(sample_loss_per_task)
            self.sgd_losses_per_tasks_per_sgd_sample[task].append(sample_loss_per_task)
            # show predictions
            _, actual_predictions = torch.max(out.data, 1)
            print(f"Train Iteration {iteration} - Task {task} - Predictions {actual_predictions} - Labels {y}")
        
        multitask_loss = get_multitask_loss(
            loss_method=self.loss_method, 
            num_tasks=self.num_tasks, 
            task_losses_per_sample=sample_losses_per_task, 
            log_vars=self.log_vars, 
            lambda_weight=self.lambda_weight, 
            dwa_step=self.dwa_step, 
            fi=self.fi
        )

        multitask_loss.backward()
        self.optimizer.step()
        
        self.train_losses_periter.append(multitask_loss.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                task_i_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                task_i_loss = ((task_i_sum.item())/check_num)
                print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
            print(150*"-")
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    task_loss = ((task_loss_sum.item())/check_num)
                    self.avg_cost[self.dwa_step, task] = task_loss

        return None
        

    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

        #TODO: DATE 1001 : Decide wether to update dwa step here or in each checkpoint?
        self.dwa_step += 1
        
        self.model.eval()

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_validloader):
                assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
                assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
                task = list(batch.keys())[0]
                inputs, labels = list(batch.values())[0]
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                out, task = self.model((inputs, task))
                task_loss = self.loss_fn(out, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(out.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
       
        val_results_row = [iteration+1, "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Iteration {iteration+1}, Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = [iteration+1, task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1}, Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')

        self.val_losses.append(total_loss)

        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        self.val_metrics.append(accuracy)
        if self.val_metrics[self.val_counter] > self.max_val_acc:
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
            self.max_val_acc = self.val_metrics[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)
        return None
    
    def inference(self):
        self.model.eval()

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_testloader):
                assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
                assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
                task = list(batch.keys())[0]
                inputs, labels = list(batch.values())[0]
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                out, task = self.model((inputs, task))
                task_loss = self.loss_fn(out, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(out.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
       
        val_results_row = ["inference", "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = ["inference", task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')
       
        return None

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing TVT                                          ### end ###
################################################################################################################################################################

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing                                            ### start ###
################################################################################################################################################################

class TrainerMTLFull:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_testloader, 
            optimizer, 
            loss_fn, 
            loss_method,
            metric_fn, 
            num_tasks,
            lr, 
            model_state, 
            csv_results_filename, 
            iterations, 
            checkpoint,
            device
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_testloader = mtl_testloader

        # Define SGD parameters
        self.sgd_samples = 1
        self.lr = lr

        # Initialize loss and metric functions
        self.loss_fn = loss_fn
        self.loss_method = loss_method
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.train_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.val_entropies = []

        # Pass model to device
        self.model = model.to(device)

        # Initialize the loss and optimizer
        self.dwa_steps = (iterations // (50*checkpoint))
        self.dwa_step = 0
        self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
        self.optimizer = optimizer(optimizer_params, lr=lr)

        if dwa_variables is not None:
            self.T = dwa_variables["T"]
            self.K = dwa_variables["K"]
            self.fi = dwa_variables["fi"]
            self.avg_cost = dwa_variables["avg_cost"]
            self.lambda_weight = dwa_variables["lambda_weight"]
    
        self.total_model_state = "/models/" + model_state + ".pth"   

        # Initialize the csv files to save the training and validation stats
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Task', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)

    def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
        if loss_method == "average":
            print("Average Loss")
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            dwa_variables = None

        elif loss_method == "uncertainty_weighting":
            print("Uncertainty Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "automatic_weighting":
            print("Automatic Weighted Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "revised_uncertainty_weighting":
            print("RUW Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "restrained_revised_uncertainty_weighting":
            print("RRUW Loss")
            fi = 2
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "dynamic_weight_average":
            log_vars = None
            print("Dynamic Weight Average Loss")
            
            #optimizer_params = [{'params': model.parameters()}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        elif loss_method == "rruw_dwa":
            print("RRUW_DWA Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)

            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        else:
            print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
        return log_vars, optimizer_params, dwa_variables
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                            Dynamic Weight Average Update Parameters                                            ###
        ######################################################################################################################
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            index = self.dwa_step
            if index == 0 or index == 1:
                self.lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                wk_t_1_all = []
                sum_exp_wk_t_1 = 0
                for task in range(self.num_tasks):
                    wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    wk_t_1_all.append(wk_t_1)
                    sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
                
                for task in range(self.num_tasks):
                    self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        
        ######################################################################################################################
        ###                                         SGD OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################

        self.optimizer.zero_grad()
        self.model.train()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
        sgd_sample_losses_per_task = []
        for task, (x, y) in batch_in_device.items():
            batch_size, channels, frames, height, width = x.size()
            with torch.set_grad_enabled(mode=True):
                out, task = self.model((x, task))
                sgd_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1) # sgd_sample_loss_per_task : torch.Size([batch_size])
            sgd_sample_loss_per_task_mean = sgd_sample_loss_per_task.mean() # sgd_sample_loss_per_task_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
            #sgd_sample_loss_per_task_mean.backward()
            sgd_sample_losses_per_task.append(sgd_sample_loss_per_task_mean)
            self.sgd_losses_per_tasks_per_sgd_sample[task].append(sgd_sample_loss_per_task_mean)
        
        sgd_multitask_loss = get_multitask_loss(
            loss_method=self.loss_method, 
            num_tasks=self.num_tasks, 
            task_losses_per_sample=sgd_sample_losses_per_task, 
            log_vars=self.log_vars, 
            lambda_weight=self.lambda_weight, 
            dwa_step=self.dwa_step, 
            fi=self.fi
        )
        sgd_multitask_loss.backward()
        
        task_routing_apply(self.model, lambda m: m.normalize_weight_gradients(self.num_tasks, self.sgd_samples))
        self.optimizer.step() 
        
        self.train_losses_periter.append(sgd_multitask_loss.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                task_i_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                task_i_loss = ((task_i_sum.item())/check_num)
                print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
            print(150*"-")
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    task_loss = ((task_loss_sum.item())/check_num)
                    self.avg_cost[self.dwa_step, task] = task_loss

        return None
        

    def evaluation(self, iteration):
        #TODO: DATE 1001 : Decide wether to update dwa step here or in each checkpoint?
        self.dwa_step += 1

        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        for idx, batch in enumerate(self.mtl_testloader):
            batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
            for task, (x, y) in batch_in_device.items():
                with torch.no_grad():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = self.model((x, task))
                    loss = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = self.metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        val_entropy = model_entropy(self.model)
        probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]

        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        self.val_entropies.append(val_entropy)
        
        val_results_row = [iteration+1, "ALL", val_loss, val_metric]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,self.num_tasks):
            val_results_row = [iteration+1, i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1} Task {i} Test loss: {val_loss_per_task[i]:.4f} Test metric: {val_metric_per_task[i]*100:.4f} %")
        print(100*'-')
        
        return None

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing                                              ### end ###
################################################################################################################################################################

"""----------------------------------------------------------------------------------------------------------------------------------------------------------"""

################################################################################################################################################################
###                  Multitask Model Train Validation Loop with Learned Weight Sharing Different Multitask Loss Calculation Methods                ### start ###
################################################################################################################################################################

class TrainerMTLLWSCustom:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_testloader, 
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
            iterations, 
            checkpoint,
            device
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_testloader = mtl_testloader

        # Define NES and SGD parameters
        self.nes_samples = nes_samples
        self.nes_lr = nes_lr
        self.sgd_samples = sgd_samples
        self.sgd_lr = sgd_lr

        # Initialize loss and metric functions
        self.loss_fn = loss_fn
        self.loss_method = loss_method
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.nes_losses_per_tasks_per_nes_sample = [[] for _ in range(0,self.num_tasks)]
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.nes_losses_periter = []
        self.sgd_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.val_entropies = []

        # Pass model to device
        self.model = model.to(device)

        # Initialize the loss and optimizer
        self.dwa_steps = (iterations // (50*checkpoint))
        self.dwa_step = 0
        self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
        self.optimizer = optimizer(optimizer_params, lr=sgd_lr)

        if dwa_variables is not None:
            self.T = dwa_variables["T"]
            self.K = dwa_variables["K"]
            self.fi = dwa_variables["fi"]
            self.nes_avg_cost = dwa_variables["nes_avg_cost"]
            self.nes_lambda_weight = dwa_variables["nes_lambda_weight"]
            self.sgd_avg_cost = dwa_variables["sgd_avg_cost"]
            self.sgd_lambda_weight = dwa_variables["sgd_lambda_weight"]
    
        self.total_model_state = "/models/" + model_state + ".pth"   

        # Initialize the csv files to save the training and validation stats
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Type', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Task', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)

    def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
        if loss_method == "average":
            print("Average Loss")
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            dwa_variables = None

        elif loss_method == "uncertainty_weighting":
            print("Uncertainty Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "automatic_weighting":
            print("Automatic Weighted Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "revised_uncertainty_weighting":
            print("RUW Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "restrained_revised_uncertainty_weighting":
            print("RRUW Loss")
            fi = 2
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "dynamic_weight_average":
            print("Dynamic Weight Average Loss")
            log_vars = None
            #optimizer_params = [{'params': model.parameters()}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 1
            nes_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            nes_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
            sgd_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            sgd_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "nes_avg_cost": nes_avg_cost,
                "nes_lambda_weight": nes_lambda_weight,
                "sgd_avg_cost": sgd_avg_cost,
                "sgd_lambda_weight": sgd_lambda_weight
            }

        elif loss_method == "rruw_dwa":
            print("RRUW_DWA Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)

            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            nes_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            nes_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
            sgd_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            sgd_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "nes_avg_cost": nes_avg_cost,
                "nes_lambda_weight": nes_lambda_weight,
                "sgd_avg_cost": sgd_avg_cost,
                "sgd_lambda_weight": sgd_lambda_weight
            }

        else:
            print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
        return log_vars, optimizer_params, dwa_variables
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                            Dynamic Weight Average Update Parameters                                            ###
        ######################################################################################################################
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            index = self.dwa_step
            if index == 0 or index == 1:
                self.nes_lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
                self.sgd_lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                nes_wk_t_1_all, sgd_wk_t_1_all = [], []
                nes_sum_exp_wk_t_1, sgd_sum_exp_wk_t_1 = 0, 0
                for task in range(self.num_tasks):
                    nes_wk_t_1 = self.nes_avg_cost[index - 1, task] / self.nes_avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    nes_wk_t_1_all.append(nes_wk_t_1)
                    nes_sum_exp_wk_t_1 += torch.exp(nes_wk_t_1 / self.T)
                    sgd_wk_t_1 = self.sgd_avg_cost[index - 1, task] / self.sgd_avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    sgd_wk_t_1_all.append(sgd_wk_t_1)
                    sgd_sum_exp_wk_t_1 += torch.exp(sgd_wk_t_1 / self.T)
                
                for task in range(self.num_tasks):
                    self.nes_lambda_weight[task, index] = ( self.K * torch.exp(nes_wk_t_1_all[task] / self.T) ) / nes_sum_exp_wk_t_1
                    self.sgd_lambda_weight[task, index] = ( self.K * torch.exp(sgd_wk_t_1_all[task] / self.T) ) / sgd_sum_exp_wk_t_1

        ######################################################################################################################
        ###                                         NES OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        if self.loss_method == "average":
            nes_samples_losses = []
            for nes_sample in range(self.nes_samples):
                learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
                nes_sample_losses_per_tasks = []
                for task, (x, y) in batch_in_device.items():
                    batch_size, channels, frames, height, width = x.size()
                    with torch.set_grad_enabled(mode=False):
                        out, task = self.model((x, task))
                        nes_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(dim=1) # nes_sample_loss_per_task : torch.Size([batch_size])  
                    nes_sample_losses_per_tasks.append(nes_sample_loss_per_task.detach())
                nes_sample_loss_concat = torch.cat(nes_sample_losses_per_tasks) # nes_sample_loss_concat : torch.Size([batch_size*num_tasks])
                nes_sample_loss = nes_sample_loss_concat.mean() # nes_sample_loss : torch.Size([]) because it is a scalar (it takes the mean of the all samples of all tasks)
                nes_samples_losses.append(nes_sample_loss)          

        else:
            nes_samples_losses = []
            for nes_sample in range(self.nes_samples):
                learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
                nes_sample_losses_per_tasks = []
                for task, (x, y) in batch_in_device.items():
                    batch_size, channels, frames, height, width = x.size()
                    with torch.set_grad_enabled(mode=False):
                        out, task = self.model((x, task))
                        nes_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(dim=1) # nes_sample_loss_per_task : torch.Size([batch_size])  
                    nes_sample_loss_per_task_mean = nes_sample_loss_per_task.mean() # nes_sample_loss_per_task_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
                    nes_sample_losses_per_tasks.append(nes_sample_loss_per_task_mean.detach())
                    self.nes_losses_per_tasks_per_nes_sample[task].append(nes_sample_loss_per_task_mean.detach())
        
                nes_sample_multitask_loss = get_multitask_loss(
                    loss_method=self.loss_method, 
                    num_tasks=self.num_tasks, 
                    task_losses_per_sample=nes_sample_losses_per_tasks, 
                    log_vars=self.log_vars, 
                    lambda_weight=self.nes_lambda_weight, 
                    dwa_step=self.dwa_step, 
                    fi=self.fi
                )
                nes_samples_losses.append(nes_sample_multitask_loss)   

        # nes_samples_losses = []
        # for nes_sample in range(self.nes_samples):
        #     learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
        #     nes_sample_losses_per_tasks = []
        #     for task, (x, y) in batch_in_device.items():
        #         batch_size, channels, frames, height, width = x.size()
        #         with torch.set_grad_enabled(mode=False):
        #             out, task = self.model((x, task))
        #             nes_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(dim=1) # nes_sample_loss_per_task : torch.Size([batch_size])  
        #         nes_sample_losses_per_tasks.append(nes_sample_loss_per_task.detach())
        #         self.nes_losses_per_tasks_per_nes_sample[task].append(nes_sample_loss_per_task.mean().detach())
        #     nes_sample_loss_concat = torch.cat(nes_sample_losses_per_tasks) # nes_sample_loss_concat : torch.Size([batch_size*num_tasks])
        #     nes_sample_loss = nes_sample_loss_concat.mean() # nes_sample_loss : torch.Size([]) because it is a scalar (it takes the mean of the all samples of all tasks)
        #     nes_samples_losses.append(nes_sample_loss)           
        
        nes_samples_losses_stacked = torch.stack(nes_samples_losses) # nested_samples_losses_stacked : torch.Size([nes_samples])
        
        descending_ranks = nes_samples_losses_stacked.argsort(descending=True).argsort()
        utilities = descending_ranks.to(torch.float32) / (descending_ranks.size(0) - 1) * 2 - 1
        learned_task_routing_apply(self.model, lambda m: m.update_routing_probs(utilities, self.nes_lr, p_min=0.001))

        nes_samples_losses_stacked_mean = nes_samples_losses_stacked.mean() # nes_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.nes_losses_periter.append(nes_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.nes_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, NES Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'NES', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            #___________________ nes update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    task_i_sum = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])
                    nes_task_loss = task_i_sum / check_num
                    #nes_task_loss = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])/check_num
                    self.nes_avg_cost[self.dwa_step, task] = nes_task_loss
                    print(f"Iteration {iteration+1} Task {task} Train loss: {nes_task_loss:.4f}")
                print(150*"-")
        
        ######################################################################################################################
        ###                                         SGD OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################

        self.optimizer.zero_grad()
        self.model.train()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        sgd_samples_losses = []
        for sgd_sample in range(self.sgd_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            sgd_sample_losses_per_task = []
            for task, (x, y) in batch_in_device.items():
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=True):
                    out, task = self.model((x, task))
                    sgd_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1) # sgd_sample_loss_per_task : torch.Size([batch_size])
                sgd_sample_loss_per_task_mean = sgd_sample_loss_per_task.mean() # sgd_sample_loss_per_task_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
                sgd_sample_losses_per_task.append(sgd_sample_loss_per_task_mean)
                self.sgd_losses_per_tasks_per_sgd_sample[task].append(sgd_sample_loss_per_task_mean)
            
            sgd_sample_multitask_loss = get_multitask_loss(
                loss_method=self.loss_method, 
                num_tasks=self.num_tasks, 
                task_losses_per_sample=sgd_sample_losses_per_task, 
                log_vars=self.log_vars, 
                lambda_weight=self.sgd_lambda_weight, 
                dwa_step=self.dwa_step, 
                fi=self.fi
            )
            sgd_sample_multitask_loss.backward()
            sgd_samples_losses.append(sgd_sample_multitask_loss.detach()) # sgd_samples_losses : list of torch.Size([]
            #sgd_samples_losses.append(sgd_sample_multitask_loss) # sgd_samples_losses : list of torch.Size([]


        task_routing_apply(self.model, lambda m: m.normalize_weight_gradients(self.num_tasks, self.sgd_samples))
        self.optimizer.step() 
        
        sgd_samples_losses_stacked = torch.stack(sgd_samples_losses) # sgd_samples_losses_stacked : torch.Size([sgd_samples])
        sgd_samples_losses_stacked_mean = sgd_samples_losses_stacked.mean() # sgd_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.sgd_losses_periter.append(sgd_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.sgd_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, SGD Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'SGD', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    sgd_task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    sgd_task_loss = ((sgd_task_loss_sum.item())/check_num)
                    self.sgd_avg_cost[self.dwa_step, task] = sgd_task_loss
                    print(f"Iteration {iteration+1} Task {task} Train loss: {sgd_task_loss:.4f}")
                print(150*"-")

        return None
        

    def evaluation(self, iteration):
        #TODO: DATE 1001 : Decide wether to update dwa step here or in each checkpoint?
        self.dwa_step += 1

        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        for idx, batch in enumerate(self.mtl_testloader):
            batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
            for task, (x, y) in batch_in_device.items():
                with torch.no_grad():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = self.model((x, task))
                    loss = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = self.metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        val_entropy = model_entropy(self.model)
        probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]

        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        self.val_entropies.append(val_entropy)
        
        val_results_row = [iteration+1, "ALL", val_loss, val_metric]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,self.num_tasks):
            val_results_row = [iteration+1, i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1} Task {i} Test loss: {val_loss_per_task[i]:.4f} Test metric: {val_metric_per_task[i]*100:.4f} %")
        print(100*'-')
        
        return None
         
        
################################################################################################################################################################
###                  Multitask Model Train Validation Loop with Learned Weight Sharing Different Multitask Loss Calculation Methods                  ### end ###
################################################################################################################################################################

################################################################################################################################################################
###                Multitask Model Train Validation Loop with Learned Weight Sharing Different Multitask Loss Calculation Methods TVT              ### start ###
################################################################################################################################################################

class TrainerMTLLWSCustomTVT:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_validloader, 
            mtl_testloader, 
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
            iterations, 
            checkpoint,
            device,
            in_media_train=False,
            pretrained_model_path=None
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_validloader = mtl_validloader
        self.mtl_testloader = mtl_testloader

        # Define NES and SGD parameters
        self.nes_samples = nes_samples
        self.nes_lr = nes_lr
        self.sgd_samples = sgd_samples
        self.sgd_lr = sgd_lr

        # Initialize loss and metric functions
        self.loss_fn = loss_fn
        self.loss_method = loss_method
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.nes_losses_per_tasks_per_nes_sample = [[] for _ in range(0,self.num_tasks)]
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.nes_losses_periter = []
        self.sgd_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.val_entropies = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0

        # Pass model to device
        if in_media_train:
            self.model = model
            model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            self.model.load_state_dict(model_checkpoint)
            self.model = self.model.to(device)
        else:
            self.model = model.to(device)

        # Initialize the loss and optimizer
        self.dwa_steps = (iterations // (50*checkpoint))
        self.dwa_step = 0
        self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
        self.optimizer = optimizer(optimizer_params, lr=sgd_lr)

        if dwa_variables is not None:
            self.T = dwa_variables["T"]
            self.K = dwa_variables["K"]
            self.fi = dwa_variables["fi"]
            self.nes_avg_cost = dwa_variables["nes_avg_cost"]
            self.nes_lambda_weight = dwa_variables["nes_lambda_weight"]
            self.sgd_avg_cost = dwa_variables["sgd_avg_cost"]
            self.sgd_lambda_weight = dwa_variables["sgd_lambda_weight"]
    
        self.total_model_state = "/models/" + model_state + ".pth"   

        # Initialize the csv files to save the training and validation stats
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Type', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Task', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

    def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
        if loss_method == "average":
            print("Average Loss")
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            dwa_variables = None

        elif loss_method == "uncertainty_weighting":
            print("Uncertainty Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "automatic_weighting":
            print("Automatic Weighted Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "revised_uncertainty_weighting":
            print("RUW Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "restrained_revised_uncertainty_weighting":
            print("RRUW Loss")
            fi = 2
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "dynamic_weight_average":
            print("Dynamic Weight Average Loss")
            log_vars = None
            #optimizer_params = [{'params': model.parameters()}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 1
            nes_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            nes_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
            sgd_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            sgd_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "nes_avg_cost": nes_avg_cost,
                "nes_lambda_weight": nes_lambda_weight,
                "sgd_avg_cost": sgd_avg_cost,
                "sgd_lambda_weight": sgd_lambda_weight
            }

        elif loss_method == "rruw_dwa":
            print("RRUW_DWA Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)

            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            nes_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            nes_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
            sgd_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            sgd_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "nes_avg_cost": nes_avg_cost,
                "nes_lambda_weight": nes_lambda_weight,
                "sgd_avg_cost": sgd_avg_cost,
                "sgd_lambda_weight": sgd_lambda_weight
            }

        else:
            print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
        return log_vars, optimizer_params, dwa_variables
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                            Dynamic Weight Average Update Parameters                                            ###
        ######################################################################################################################
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            index = self.dwa_step
            if index == 0 or index == 1:
                self.nes_lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
                self.sgd_lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                nes_wk_t_1_all, sgd_wk_t_1_all = [], []
                nes_sum_exp_wk_t_1, sgd_sum_exp_wk_t_1 = 0, 0
                for task in range(self.num_tasks):
                    nes_wk_t_1 = self.nes_avg_cost[index - 1, task] / self.nes_avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    nes_wk_t_1_all.append(nes_wk_t_1)
                    nes_sum_exp_wk_t_1 += torch.exp(nes_wk_t_1 / self.T)
                    sgd_wk_t_1 = self.sgd_avg_cost[index - 1, task] / self.sgd_avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    sgd_wk_t_1_all.append(sgd_wk_t_1)
                    sgd_sum_exp_wk_t_1 += torch.exp(sgd_wk_t_1 / self.T)
                
                for task in range(self.num_tasks):
                    self.nes_lambda_weight[task, index] = ( self.K * torch.exp(nes_wk_t_1_all[task] / self.T) ) / nes_sum_exp_wk_t_1
                    self.sgd_lambda_weight[task, index] = ( self.K * torch.exp(sgd_wk_t_1_all[task] / self.T) ) / sgd_sum_exp_wk_t_1

        ######################################################################################################################
        ###                                         NES OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        nes_samples_losses = []
        for nes_sample in range(self.nes_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            nes_sample_losses_per_tasks = []
            for task, (x, y) in batch_in_device.items():
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=False):
                    out, task = self.model((x, task))
                    nes_sample_loss_per_task = self.loss_fn(out, y)                                             # reduction mean tensor(LOSS_VALUE, grad_fn=<NllLossBackward0>)                               
                nes_sample_losses_per_tasks.append(nes_sample_loss_per_task.detach())                           # adds a tensor of size [] (has the task's loss value) to the list
                self.nes_losses_per_tasks_per_nes_sample[task].append(nes_sample_loss_per_task.detach())
            nes_sample_loss = get_multitask_loss(
                loss_method=self.loss_method, 
                num_tasks=self.num_tasks, 
                task_losses_per_sample=nes_sample_losses_per_tasks, 
                log_vars=self.log_vars, 
                lambda_weight=self.nes_lambda_weight, 
                dwa_step=self.dwa_step, 
                fi=self.fi
            )
            nes_samples_losses.append(nes_sample_loss)           
        
        nes_samples_losses_stacked = torch.stack(nes_samples_losses) # nested_samples_losses_stacked : torch.Size([nes_samples])
        
        descending_ranks = nes_samples_losses_stacked.argsort(descending=True).argsort()
        utilities = descending_ranks.to(torch.float32) / (descending_ranks.size(0) - 1) * 2 - 1
        learned_task_routing_apply(self.model, lambda m: m.update_routing_probs(utilities, self.nes_lr, p_min=0.001))

        nes_samples_losses_stacked_mean = nes_samples_losses_stacked.mean() # nes_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.nes_losses_periter.append(nes_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.nes_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, NES Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'NES', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            #___________________ nes update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    task_i_sum = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])
                    nes_task_loss = task_i_sum / check_num
                    #nes_task_loss = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])/check_num
                    self.nes_avg_cost[self.dwa_step, task] = nes_task_loss
                    print(f"Iteration {iteration+1} Task {task} NES loss: {nes_task_loss:.4f}")
                print(150*"-")
        
        ######################################################################################################################
        ###                                         SGD OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################

        self.optimizer.zero_grad()
        self.model.train()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        sgd_samples_losses = []
        for sgd_sample in range(self.sgd_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            sgd_sample_losses_per_task = []
            for task, (x, y) in batch_in_device.items():
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=True):
                    out, task = self.model((x, task))
                    sgd_sample_loss_per_task = self.loss_fn(out, y)                                     # reduction mean tensor(LOSS_VALUE, grad_fn=<NllLossBackward0>)
                sgd_sample_losses_per_task.append(sgd_sample_loss_per_task)
                self.sgd_losses_per_tasks_per_sgd_sample[task].append(sgd_sample_loss_per_task)
            
            sgd_sample_multitask_loss = get_multitask_loss(
                loss_method=self.loss_method, 
                num_tasks=self.num_tasks, 
                task_losses_per_sample=sgd_sample_losses_per_task, 
                log_vars=self.log_vars, 
                lambda_weight=self.sgd_lambda_weight, 
                dwa_step=self.dwa_step, 
                fi=self.fi
            )
            sgd_sample_multitask_loss.backward()
            sgd_samples_losses.append(sgd_sample_multitask_loss.detach()) # sgd_samples_losses : list of torch.Size([]
            #sgd_samples_losses.append(sgd_sample_multitask_loss) # sgd_samples_losses : list of torch.Size([]


        task_routing_apply(self.model, lambda m: m.normalize_weight_gradients(self.num_tasks, self.sgd_samples))
        self.optimizer.step() 
        
        sgd_samples_losses_stacked = torch.stack(sgd_samples_losses) # sgd_samples_losses_stacked : torch.Size([sgd_samples])
        sgd_samples_losses_stacked_mean = sgd_samples_losses_stacked.mean() # sgd_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.sgd_losses_periter.append(sgd_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.sgd_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, SGD Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'SGD', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    sgd_task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    sgd_task_loss = ((sgd_task_loss_sum.item())/check_num)
                    self.sgd_avg_cost[self.dwa_step, task] = sgd_task_loss
                    print(f"Iteration {iteration+1} Task {task} Train loss: {sgd_task_loss:.4f}")
                print(150*"-")

        return None
        

    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

        self.dwa_step += 1
        
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_validloader):
                assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
                assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
                task = list(batch.keys())[0]
                inputs, labels = list(batch.values())[0]
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                out, task = self.model((inputs, task))
                task_loss = self.loss_fn(out, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(out.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
       
        val_results_row = [iteration+1, "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Iteration {iteration+1}, Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = [iteration+1, task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1}, Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')

        self.val_losses.append(total_loss)

        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        self.val_metrics.append(accuracy)
        if self.val_metrics[self.val_counter] > self.max_val_acc:
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
            self.max_val_acc = self.val_metrics[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)
        return None
    
    def inference(self):
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_validloader):
                assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
                assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
                task = list(batch.keys())[0]
                inputs, labels = list(batch.values())[0]
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                out, task = self.model((inputs, task))
                task_loss = self.loss_fn(out, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(out.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
        
        val_results_row = ["Inference", "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = ["Inference", task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')
        
        return None
         
        
################################################################################################################################################################
###                  Multitask Model Train Validation Loop with Learned Weight Sharing Different Multitask Loss Calculation Methods TVT              ### end ###
################################################################################################################################################################

"""----------------------------------------------------------------------------------------------------------------------------------------------------------"""

################################################################################################################################################################
###                            Multitask Model Train Validation Loop with Learned Weight Sharing PAPER IMPLEMENTATION                              ### start ###
################################################################################################################################################################

class TrainerMTLLWS:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_testloader, 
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
            checkpoint,
            device
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_testloader = mtl_testloader

        # Define NES and SGD parameters
        self.nes_samples = nes_samples
        self.nes_lr = nes_lr
        self.sgd_samples = sgd_samples
        self.sgd_lr = sgd_lr

        # Initialize loss and metric functions
        self.loss_fn = loss_fn
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.nes_losses_per_tasks_per_nes_sample = [[] for _ in range(0,self.num_tasks)]
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.nes_losses_periter = []
        self.sgd_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.val_entropies = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0
        
        # Pass model to device
        self.model = model.to(device)

        # Initialize the loss and optimizer
        self.optimizer = optimizer(self.model.parameters(), lr=sgd_lr)

        # Initialize model state name
        self.total_model_state = "/models/" + model_state + ".pth"   

        # Initialize the csv files to save the training and validation stats
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Type', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Task', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                                         NES OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        nes_samples_losses = []
        for nes_sample in range(self.nes_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            nes_sample_losses_per_tasks = []
            for task, (x, y) in batch_in_device.items():
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=False):
                    out, task = self.model((x, task))
                    nes_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(dim=1) # nes_sample_loss_per_task : torch.Size([batch_size])  
                nes_sample_losses_per_tasks.append(nes_sample_loss_per_task.detach())
            nes_sample_loss_concat = torch.cat(nes_sample_losses_per_tasks) # nes_sample_loss_concat : torch.Size([batch_size*num_tasks])
            nes_sample_loss = nes_sample_loss_concat.mean() # nes_sample_loss : torch.Size([]) because it is a scalar (it takes the mean of the all samples of all tasks)
            nes_samples_losses.append(nes_sample_loss)          
            
        nes_samples_losses_stacked = torch.stack(nes_samples_losses) # nested_samples_losses_stacked : torch.Size([nes_samples])
        
        descending_ranks = nes_samples_losses_stacked.argsort(descending=True).argsort()
        utilities = descending_ranks.to(torch.float32) / (descending_ranks.size(0) - 1) * 2 - 1
        learned_task_routing_apply(self.model, lambda m: m.update_routing_probs(utilities, self.nes_lr, p_min=0.001))

        nes_samples_losses_stacked_mean = nes_samples_losses_stacked.mean() # nes_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.nes_losses_periter.append(nes_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.nes_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, NES Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'NES', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                nes_task_loss = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])/check_num
                print(f"Iteration {iteration+1} Task {task} Train loss: {nes_task_loss:.4f}")
            print(150*"-")

        ######################################################################################################################
        ###                                         SGD OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################

        self.optimizer.zero_grad()
        self.model.train()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        sgd_samples_losses = []
        for sgd_sample in range(self.sgd_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            sgd_sample_losses_per_task = []
            for task, (x, y) in batch_in_device.items():
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=True):
                    out, task = self.model((x, task))
                    sgd_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1) # sgd_sample_loss_per_task : torch.Size([batch_size])
                sgd_sample_loss_per_task_mean = sgd_sample_loss_per_task.mean() # sgd_sample_loss_per_task_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
                sgd_sample_loss_per_task_mean.backward()
                sgd_sample_losses_per_task.append(sgd_sample_loss_per_task.detach())
            sgd_sample_losses_per_task_concat = torch.cat(sgd_sample_losses_per_task) # sgd_sample_losses_per_task_concat : torch.Size([batch_size*num_tasks])
            sgd_sample_loss = sgd_sample_losses_per_task_concat.mean() # sgd_sample_loss : torch.Size([]) because it is a scalar (it takes the mean of the all samples of all tasks)
            sgd_samples_losses.append(sgd_sample_loss)

        task_routing_apply(self.model, lambda m: m.normalize_weight_gradients(self.num_tasks, self.sgd_samples))
        self.optimizer.step() 
        
        sgd_samples_losses_stacked = torch.stack(sgd_samples_losses) # sgd_samples_losses_stacked : torch.Size([sgd_samples])
        sgd_samples_losses_stacked_mean = sgd_samples_losses_stacked.mean() # sgd_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.sgd_losses_periter.append(sgd_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.sgd_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, SGD Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'SGD', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                sgd_task_loss = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])/check_num
                print(f"Iteration {iteration+1} Task {task} Train loss: {sgd_task_loss:.4f}")
            print(150*"-")

        return None
        

    def evaluation(self, iteration):
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        for idx, batch in enumerate(self.mtl_testloader):
            batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
            for task, (x, y) in batch_in_device.items():
                with torch.no_grad():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = self.model((x, task))
                    loss = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = self.metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        val_entropy = model_entropy(self.model)
        probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]

        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        self.val_entropies.append(val_entropy)
        
        val_results_row = [iteration+1, "ALL", val_loss, val_metric]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,self.num_tasks):
            val_results_row = [iteration+1, i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1} Task {i} Test loss: {val_loss_per_task[i]:.4f} Test metric: {val_metric_per_task[i]*100:.4f} %")
        print(100*'-')
        
        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        
        if self.val_losses[self.val_counter] < self.min_val_loss:
            print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
            self.min_val_loss = self.val_losses[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        # if self.val_metrics[self.val_counter] > self.max_val_acc:
        #     print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
        #     self.max_val_acc = self.val_metrics[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)

        return None

################################################################################################################################################################
###                            Multitask Model Train Validation Loop with Learned Weight Sharing PAPER IMPLEMENTATION                                ### end ###
################################################################################################################################################################

################################################################################################################################################################
###                            Multitask Model Train Validation Loop with Learned Weight Sharing PAPER IMPLEMENTATION TVT                          ### start ###
################################################################################################################################################################

class TrainerMTLLWSTVT:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_validloader,
            mtl_testloader, 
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
            checkpoint,
            device
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_validloader = mtl_validloader
        self.mtl_testloader = mtl_testloader

        # Define NES and SGD parameters
        self.nes_samples = nes_samples
        self.nes_lr = nes_lr
        self.sgd_samples = sgd_samples
        self.sgd_lr = sgd_lr

        # Initialize loss and metric functions
        self.loss_fn = loss_fn
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.nes_losses_per_tasks_per_nes_sample = [[] for _ in range(0,self.num_tasks)]
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.nes_losses_periter = []
        self.sgd_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.val_entropies = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0
        
        # Pass model to device
        self.model = model.to(device)

        # Initialize the loss and optimizer
        self.optimizer = optimizer(self.model.parameters(), lr=sgd_lr)

        # Initialize model state name
        self.total_model_state = "/models/" + model_state + ".pth"   

        # Initialize the csv files to save the training and validation stats
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Type', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Task', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)
        
        print("*"*100)
        print("*****"," "*30,"Training Loop Iteration 0"," "*30,"*****")
        print("*"*100)
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                                         NES OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        nes_samples_losses = []
        for nes_sample in range(self.nes_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            nes_sample_losses_per_tasks = []
            for task, (x, y) in batch_in_device.items():
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=False):
                    out, task = self.model((x, task))
                    nes_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(dim=1) # nes_sample_loss_per_task : torch.Size([batch_size])  
                nes_sample_losses_per_tasks.append(nes_sample_loss_per_task.detach())
                self.nes_losses_per_tasks_per_nes_sample[task].append(nes_sample_loss_per_task.detach().mean())
            nes_sample_loss_concat = torch.cat(nes_sample_losses_per_tasks) # nes_sample_loss_concat : torch.Size([batch_size*num_tasks])
            nes_sample_loss = nes_sample_loss_concat.mean() # nes_sample_loss : torch.Size([]) because it is a scalar (it takes the mean of the all samples of all tasks)
            nes_samples_losses.append(nes_sample_loss) # list of tensors of size torch.Size([]) (scalar)    
            
        nes_samples_losses_stacked = torch.stack(nes_samples_losses) # nested_samples_losses_stacked : torch.Size([nes_samples])
        
        descending_ranks = nes_samples_losses_stacked.argsort(descending=True).argsort()
        utilities = descending_ranks.to(torch.float32) / (descending_ranks.size(0) - 1) * 2 - 1
        learned_task_routing_apply(self.model, lambda m: m.update_routing_probs(utilities, self.nes_lr, p_min=0.001))

        nes_samples_losses_stacked_mean = nes_samples_losses_stacked.mean() # nes_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.nes_losses_periter.append(nes_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.nes_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, NES Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'NES', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                nes_task_loss = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])/check_num
                print(f"Iteration {iteration+1} Task {task} Train loss: {nes_task_loss:.4f}")
            print(150*"-")

        ######################################################################################################################
        ###                                         SGD OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################

        self.optimizer.zero_grad()
        self.model.train()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        sgd_samples_losses = []
        for sgd_sample in range(self.sgd_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            sgd_sample_losses_per_task = []
            for task, (x, y) in batch_in_device.items():
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=True):
                    out, task = self.model((x, task))
                    sgd_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1) # sgd_sample_loss_per_task : torch.Size([batch_size])
                sgd_sample_loss_per_task_mean = sgd_sample_loss_per_task.mean() # sgd_sample_loss_per_task_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
                sgd_sample_loss_per_task_mean.backward()
                sgd_sample_losses_per_task.append(sgd_sample_loss_per_task.detach())
                self.sgd_losses_per_tasks_per_sgd_sample[task].append(sgd_sample_loss_per_task.detach().mean())
            sgd_sample_losses_per_task_concat = torch.cat(sgd_sample_losses_per_task) # sgd_sample_losses_per_task_concat : torch.Size([batch_size*num_tasks])
            sgd_sample_loss = sgd_sample_losses_per_task_concat.mean() # sgd_sample_loss : torch.Size([]) because it is a scalar (it takes the mean of the all samples of all tasks)
            sgd_samples_losses.append(sgd_sample_loss)
        task_routing_apply(self.model, lambda m: m.normalize_weight_gradients(self.num_tasks, self.sgd_samples))
        self.optimizer.step() 
        
        sgd_samples_losses_stacked = torch.stack(sgd_samples_losses) # sgd_samples_losses_stacked : torch.Size([sgd_samples])
        sgd_samples_losses_stacked_mean = sgd_samples_losses_stacked.mean() # sgd_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.sgd_losses_periter.append(sgd_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.sgd_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, SGD Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'SGD', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                sgd_task_loss = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])/check_num
                print(f"Iteration {iteration+1} Task {task} Train loss: {sgd_task_loss:.4f}")
            print(150*"-")

        return None
        

    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)

        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_validloader):
                batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
                for task, (x, y) in batch_in_device.items():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = self.model((x, task))
                    loss = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = self.metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        val_entropy = model_entropy(self.model)
        probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]

        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        self.val_entropies.append(val_entropy)
        
        val_results_row = [iteration+1, "ALL", val_loss, val_metric]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,self.num_tasks):
            val_results_row = [iteration+1, i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1} Task {i} Test loss: {val_loss_per_task[i]:.4f} Test metric: {val_metric_per_task[i]*100:.4f} %")
        print(100*'-')
        
        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        
        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        if self.val_metrics[self.val_counter] > self.max_val_acc:
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
            self.max_val_acc = self.val_metrics[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)

        return None
    
    def inference(self):
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        for idx, batch in enumerate(self.mtl_testloader):
            batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
            for task, (x, y) in batch_in_device.items():
                with torch.no_grad():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = self.model((x, task))
                    loss = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = self.metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        val_entropy = model_entropy(self.model)
        probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]

        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        self.val_entropies.append(val_entropy)
        
        val_results_row = ["inference", "ALL", val_loss, val_metric]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,self.num_tasks):
            val_results_row = ["inference", i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Task {i} Test loss: {val_loss_per_task[i]:.4f} Test metric: {val_metric_per_task[i]*100:.4f} %")
        print(100*'-')
        
        return None

################################################################################################################################################################
###                            Multitask Model Train Validation Loop with Learned Weight Sharing PAPER IMPLEMENTATION TVT                            ### end ###
################################################################################################################################################################

"""----------------------------------------------------------------------------------------------------------------------------------------------------------"""

################################################################################################################################################################
###                                       Multitask Model Train Validation Loop with Cross Stich Sharing                                           ### start ###
################################################################################################################################################################

class TrainerMTLCrossStitch:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_testloader, 
            optimizer, 
            loss_fn, 
            loss_method,
            metric_fn, 
            num_tasks,
            lr, 
            model_state, 
            csv_results_filename, 
            iterations, 
            checkpoint,
            device
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_testloader = mtl_testloader

        # Initialize loss and metric functions
        self.lr = lr
        self.loss_fn = loss_fn
        self.loss_method = loss_method
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.train_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0

        # Pass model to device
        self.model = model.to(device)

        # Initialize the loss and optimizer
        self.dwa_steps = (iterations // (50*checkpoint))
        self.dwa_step = 0
        self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
        self.optimizer = optimizer(optimizer_params, lr=lr)

        if dwa_variables is not None:
            self.T = dwa_variables["T"]
            self.K = dwa_variables["K"]
            self.fi = dwa_variables["fi"]
            self.avg_cost = dwa_variables["avg_cost"]
            self.lambda_weight = dwa_variables["lambda_weight"]
    
        self.total_model_state = "/models/" + model_state + ".pth"   

        # Initialize the csv files to save the training and validation stats
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Task', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

    def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
        if loss_method == "average":
            print("Average Loss")
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            dwa_variables = None

        elif loss_method == "uncertainty_weighting":
            print("Uncertainty Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "automatic_weighting":
            print("Automatic Weighted Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "revised_uncertainty_weighting":
            print("RUW Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "restrained_revised_uncertainty_weighting":
            print("RRUW Loss")
            fi = 2
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "dynamic_weight_average":
            log_vars = None
            print("Dynamic Weight Average Loss")
            
            #optimizer_params = [{'params': model.parameters()}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        elif loss_method == "rruw_dwa":
            print("RRUW_DWA Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)

            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        else:
            print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
        return log_vars, optimizer_params, dwa_variables
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                            Dynamic Weight Average Update Parameters                                            ###
        ######################################################################################################################
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            index = self.dwa_step
            if index == 0 or index == 1:
                self.lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                wk_t_1_all = []
                sum_exp_wk_t_1 = 0
                for task in range(self.num_tasks):
                    wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    wk_t_1_all.append(wk_t_1)
                    sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
                
                for task in range(self.num_tasks):
                    self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        
        ######################################################################################################################
        ###                                          Training Method                                                       ###
        ######################################################################################################################
        self.model.train()                   
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}

        self.optimizer.zero_grad()
                
        # sample_losses_per_task = []
        # for task, (x, y) in batch_in_device.items():
        #     out, task = self.model((x, task))
        #     sample_loss_per_task = self.loss_fn(out, y)
        #     sample_losses_per_task.append(sample_loss_per_task)
        #     self.sgd_losses_per_tasks_per_sgd_sample[task].append(sample_loss_per_task)
        
        output = self.model(batch_in_device)
        sample_losses_per_task = []
        for task, (x, y) in output.items():
            sample_loss_per_task = self.loss_fn(x, y)
            sample_losses_per_task.append(sample_loss_per_task)
            self.sgd_losses_per_tasks_per_sgd_sample[task].append(sample_loss_per_task)
        
        multitask_loss = get_multitask_loss(
            loss_method=self.loss_method, 
            num_tasks=self.num_tasks, 
            task_losses_per_sample=sample_losses_per_task, 
            log_vars=self.log_vars, 
            lambda_weight=self.lambda_weight, 
            dwa_step=self.dwa_step, 
            fi=self.fi
        )

        self.train_losses_periter.append(multitask_loss.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                task_i_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                task_i_loss = ((task_i_sum.item())/check_num)
                print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
            print(150*"-")
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    task_loss = ((task_loss_sum.item())/check_num)
                    self.avg_cost[self.dwa_step, task] = task_loss
        
        multitask_loss.backward()
        self.optimizer.step() 
        
        return None
        

    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

        #TODO: DATE 1001 : Decide wether to update dwa step here or in each checkpoint?
        self.dwa_step += 1
        
        self.model.eval()

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_testloader):
                batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
                output = self.model(batch_in_device)
                outputs = list(output.items())
                assert len(outputs) == 1 , "only one task is allowed in evaluation"
                task, (inputs, labels) = outputs[0]
                task_loss = self.loss_fn(inputs, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(inputs.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
       
        val_results_row = [iteration+1, "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Iteration {iteration+1}, Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = [iteration+1, task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1}, Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')

        self.val_losses.append(total_loss)
        self.val_metrics.append(accuracy)
        
        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        if self.val_metrics[self.val_counter] > self.max_val_acc:
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
            self.max_val_acc = self.val_metrics[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)
        return None

################################################################################################################################################################
###                                        Multitask Model Train Validation Loop with Cross Stich Sharing                                            ### end ###
################################################################################################################################################################

################################################################################################################################################################
###                                       Multitask Model Train Validation Loop with Cross Stich Sharing TVT                                       ### start ###
################################################################################################################################################################

class TrainerMTLCrossStitchTVT:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_validloader,
            mtl_testloader, 
            optimizer, 
            loss_fn, 
            loss_method,
            metric_fn, 
            num_tasks,
            lr, 
            model_state, 
            csv_results_filename, 
            iterations, 
            checkpoint,
            device
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_validloader = mtl_validloader
        self.mtl_testloader = mtl_testloader

        # Initialize loss and metric functions
        self.lr = lr
        self.loss_fn = loss_fn
        self.loss_method = loss_method
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.train_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0

        # Pass model to device
        self.model = model.to(device)

        # Initialize the loss and optimizer
        self.dwa_steps = (iterations // (50*checkpoint))
        self.dwa_step = 0
        self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
        self.optimizer = optimizer(optimizer_params, lr=lr)

        if dwa_variables is not None:
            self.T = dwa_variables["T"]
            self.K = dwa_variables["K"]
            self.fi = dwa_variables["fi"]
            self.avg_cost = dwa_variables["avg_cost"]
            self.lambda_weight = dwa_variables["lambda_weight"]
    
        self.total_model_state = "/models/" + model_state + ".pth"   

        # Initialize the csv files to save the training and validation stats
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Task', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

    def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
        if loss_method == "average":
            print("Average Loss")
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            dwa_variables = None

        elif loss_method == "uncertainty_weighting":
            print("Uncertainty Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "automatic_weighting":
            print("Automatic Weighted Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "revised_uncertainty_weighting":
            print("RUW Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "restrained_revised_uncertainty_weighting":
            print("RRUW Loss")
            fi = 2
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "dynamic_weight_average":
            log_vars = None
            print("Dynamic Weight Average Loss")
            
            #optimizer_params = [{'params': model.parameters()}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        elif loss_method == "rruw_dwa":
            print("RRUW_DWA Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)

            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        else:
            print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
        return log_vars, optimizer_params, dwa_variables
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                            Dynamic Weight Average Update Parameters                                            ###
        ######################################################################################################################
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            index = self.dwa_step
            if index == 0 or index == 1:
                self.lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                wk_t_1_all = []
                sum_exp_wk_t_1 = 0
                for task in range(self.num_tasks):
                    wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    wk_t_1_all.append(wk_t_1)
                    sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
                
                for task in range(self.num_tasks):
                    self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        
        ######################################################################################################################
        ###                                          Training Method                                                       ###
        ######################################################################################################################
        self.model.train()                   
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}

        self.optimizer.zero_grad()
                
        # sample_losses_per_task = []
        # for task, (x, y) in batch_in_device.items():
        #     out, task = self.model((x, task))
        #     sample_loss_per_task = self.loss_fn(out, y)
        #     sample_losses_per_task.append(sample_loss_per_task)
        #     self.sgd_losses_per_tasks_per_sgd_sample[task].append(sample_loss_per_task)
        
        output = self.model(batch_in_device)
        sample_losses_per_task = []
        for task, (x, y) in output.items():
            sample_loss_per_task = self.loss_fn(x, y)
            sample_losses_per_task.append(sample_loss_per_task)
            self.sgd_losses_per_tasks_per_sgd_sample[task].append(sample_loss_per_task)
            _, predictions = torch.max(x.data, 1)
            print(f"Train Iteration {iteration} - Task {task} - Predictions {predictions} - Labels {y}")

        multitask_loss = get_multitask_loss(
            loss_method=self.loss_method, 
            num_tasks=self.num_tasks, 
            task_losses_per_sample=sample_losses_per_task, 
            log_vars=self.log_vars, 
            lambda_weight=self.lambda_weight, 
            dwa_step=self.dwa_step, 
            fi=self.fi
        )

        multitask_loss.backward()
        self.optimizer.step() 

        self.train_losses_periter.append(multitask_loss.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
            print(150*"-")
            print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                task_i_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                task_i_loss = ((task_i_sum.item())/check_num)
                print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
            print(150*"-")
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    task_loss = ((task_loss_sum.item())/check_num)
                    self.avg_cost[self.dwa_step, task] = task_loss
                
        return None
        

    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

        #TODO: DATE 1001 : Decide wether to update dwa step here or in each checkpoint?
        self.dwa_step += 1
        
        self.model.eval()

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_validloader):
                batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
                output = self.model(batch_in_device)
                outputs = list(output.items())
                assert len(outputs) == 1 , "only one task is allowed in evaluation"
                task, (inputs, labels) = outputs[0]
                task_loss = self.loss_fn(inputs, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(inputs.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
       
        val_results_row = [iteration+1, "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Iteration {iteration+1}, Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = [iteration+1, task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1}, Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')

        self.val_losses.append(total_loss)
        self.val_metrics.append(accuracy)
        
        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        if self.val_metrics[self.val_counter] > self.max_val_acc:
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
            self.max_val_acc = self.val_metrics[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)
        return None
    
    def inference(self):
        self.model.eval()

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_testloader):
                batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
                output = self.model(batch_in_device)
                outputs = list(output.items())
                assert len(outputs) == 1 , "only one task is allowed in evaluation"
                task, (inputs, labels) = outputs[0]
                task_loss = self.loss_fn(inputs, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(inputs.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
       
        val_results_row = ["inference", "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = ["inference", task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')

        return None

################################################################################################################################################################
###                                        Multitask Model Train Validation Loop with Cross Stich Sharing TVT                                        ### end ###
################################################################################################################################################################

"""----------------------------------------------------------------------------------------------------------------------------------------------------------"""

################################################################################################################################################################
###                                       Multitask Model Train Validation Loop with Cross Stich Sharing TVT                                       ### start ###
################################################################################################################################################################

def are_all_labels_same(list_of_batched_labels):
    first_batched_labels = list_of_batched_labels[0]  
    for batched_labels in list_of_batched_labels:
        for i in range(batched_labels.size(0)):
            if batched_labels[i].item() != first_batched_labels[i].item():
                return False  
    return True

class TrainerMTLMultimodalTVT:
    def __init__(
            self,
            model, 
            mtl_trainloader, 
            mtl_validloader,
            mtl_testloader, 
            optimizer, 
            criterion,
            lr, 
            lr_scheduler,
            model_state, 
            csv_results_filename,
            model_name,
            task_type, 
            checkpoint, 
            pretrained_or_simple,
            device
        ) -> None:
        
        
        # All the declares needed for the training
        ## Declare loaders
        #self.train_loader = train_loader
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_validloader = mtl_validloader
        self.mtl_testloader = mtl_testloader

        ## Declare loss function
        self.criterion = criterion

        ## Declare pretrained or simple choser variable
        self.pretrained_or_simple = pretrained_or_simple

        ## Declare checkpoint
        self.checkpoint = checkpoint

        ## Declare device
        self.device = device

        # Declare model name
        self.model_name = model_name
        self.task_type = task_type

        ## Declare model
        self.model = model.to(device)

        ## Declare optimizer
        self.lr = lr
        #self.optimizer = optimizer(self.model.parameters(), lr=self.lr, momentum=0.9, weight_decay=5e-4)           # for SGD
        self.optimizer = optimizer(model.parameters(), lr=lr, weight_decay=5e-4)                                    # for Adam
        
        ## Declare LR scheduler
        self.lr_scheduler = lr_scheduler
        if lr_scheduler == "ReduceLROnPlateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=self.optimizer, mode='min', factor=0.1, patience=4)
        elif lr_scheduler == "StepLR":
            self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer=self.optimizer, step_size=1000, gamma=0.1)   
        else:
            print("No Scheduler declared")

        ## Declare model_state name
        self.total_model_state = "/models/" + model_state + ".pth"   
        
        ## Declare csv file names
        ### Train
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        ### Validation
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)
        
        ### Evaluation
        self.eval_file_path = "/training_stats/" + csv_results_filename + '_evaluation.csv'
        eval_header = ['Model', 'Task', 'Iteration', 'Metric']
        with open(self.eval_file_path, 'w', newline='') as csv_eval:
            eval_writer = csv.writer(csv_eval)
            eval_writer.writerow(eval_header)
        
        ## Declare lists to track the losses
        self.train_losses, self.val_losses, self.val_accs = [], [], []

        # validation counter 
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0

        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)
        
    def trainstep(self, iteration):
        self.model.train()
        if "pretrained" in self.pretrained_or_simple:
            self.model.model.train()
        
        batch = next(self.mtl_trainloader)
        inputs, labels = batch
        inputs = (inputs[0].to(self.device), inputs[1].to(self.device))
        labels = labels.to(self.device)
        
        self.optimizer.zero_grad()
        
        predictions = self.model.forward(inputs)
        
        train_loss = self.criterion(predictions, labels)
        
        train_loss.backward()
        self.optimizer.step()

        self.train_losses.append(train_loss.item())

        _, actual_predictions = torch.max(predictions.data, 1)
        print(f"Train Iteration {iteration} - Loss {train_loss.item():.4f} - Predictions {actual_predictions} - Labels {labels}")

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = iteration-self.checkpoint
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.train_losses[check_start:check_end])/check_num
            print(100*"-")
            print (f'Iteration {iteration}, Loss: {checkpoint_loss:.4f}')
            print(100*"-")
            train_results_row = [iteration, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
        
        return None

    def validation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)

        self.model.eval()
        if "pretrained" in self.pretrained_or_simple:
            self.model.model.eval()
        val_batch_losses, val_accuracies = [], []
        total_predictions, correct = 0, 0 
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_validloader):
                inputs, labels = batch
                inputs = (inputs[0].to(self.device), inputs[1].to(self.device))
                labels = labels.to(self.device)
                model_outputs = self.model.forward(inputs)
                val_loss = self.criterion(model_outputs, labels)
                val_batch_losses.append(val_loss.item())
                _, predictions = torch.max(model_outputs.data, 1)
                total_predictions += labels.size(0)
                correct += (predictions == labels).sum().item()
                print(f"Validation Iteration {idx} - Loss {val_loss.item():.4f} - Predictions {predictions} - Labels {labels}")
        val_loss = np.mean(val_batch_losses)
        accuracy = correct/total_predictions
        val_accuracies.append(accuracy)
        print(f"Validation Iteration {iteration} - Accuracy {accuracy*100:.2f} % ")

        self.val_losses.append(val_loss)
        val_results_row = [iteration+1, val_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        self.val_losses.append(val_loss)
        self.val_accs.append(np.round(accuracy*100, decimals=2))

        if self.lr_scheduler == "ReduceLROnPlateau":
            self.scheduler.step(val_loss)
        
        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)
        
        if self.val_accs[self.val_counter] > self.max_val_acc:
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_accs[self.val_counter]}, Saving The Model...')
            self.max_val_acc = self.val_accs[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1

        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)
        return None

    def evaluation(self):
        print("*"*100)
        print("*****"," "*35,"Inference"," "*35,"*****")
        print("*"*100)
        self.model.eval()
        if "pretrained" in self.pretrained_or_simple:
            self.model.model.eval()
        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0
        with torch.no_grad():
            for idx, batch in enumerate(tqdm(self.mtl_testloader)):
                inputs, labels = batch
                inputs = (inputs[0].to(self.device), inputs[1].to(self.device))
                labels = labels.to(self.device)
                model_outputs = self.model.forward(inputs)
                _, predictions = torch.max(model_outputs.data, 1)
                total_predictions += labels.size(0)
                correct += (predictions == labels).sum().item()
                all_predictions.append(predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
        accuracy = correct/total_predictions
        print(100*"~")
        print("Models accuracy {:.2f} % ".format(accuracy*100))
        print(100*"~")

        metric_value = np.round(accuracy*100, 2)
        eval_results_row = [self.model_name, self.task_type, metric_value]
        with open(self.eval_file_path, 'a', newline='') as csv_eval:
            eval_writer = csv.writer(csv_eval)
            eval_writer.writerow(eval_results_row)

        for i in range(len(all_predictions)):
            print(f"all_predictions[{i}]: {all_predictions[i]}")
            print(f"all_labels[{i}]: {all_labels[i]}")
            print(100*"-")
            for j in range(len(all_predictions[i])):
                eval_results_row = ["Predictions - Labels", f"Batch {i} Sample {j}", all_predictions[i][j], all_labels[i][j]]
                with open(self.eval_file_path, 'a', newline='') as csv_eval:
                    eval_writer = csv.writer(csv_eval)
                    eval_writer.writerow(eval_results_row)
        return None

################################################################################################################################################################
###                                        Multitask Model Train Validation Loop with Cross Stich Sharing TVT                                        ### end ###
################################################################################################################################################################
