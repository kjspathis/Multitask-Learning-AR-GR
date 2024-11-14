import csv
import numpy as np
import torch
from tqdm import tqdm

from utils.mtl_loss_methods import get_multitask_loss, get_multitask_loss_method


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
        self.losses_per_tasks = [[] for _ in range(0,self.num_tasks)]
        self.preds_per_tasks = [[] for _ in range(0,self.num_tasks)]
        self.labels_per_tasks = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.train_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0
        self.train_preds = []
        self.train_labels = []
        self.acc_or_loss = [False, False]
        self.acc_or_loss_counter = 0

        # Pass model to device
        if in_media_train:
            self.model = model
            model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            self.model.load_state_dict(model_checkpoint)
            self.model = self.model.to(device)
        else:
            self.model = model.to(device)

        # Initialize the loss and optimizer
        self.multitask_loss_calculator = get_multitask_loss_method(
            loss_method=loss_method, 
            num_tasks=num_tasks, 
            dwa_step=0, 
            # dwa_steps=(iterations // (50*checkpoint)), 
            dwa_steps=(iterations // checkpoint), 
            T=2, 
            K=num_tasks, 
            fi=1
        )

        optimizer_params = [{'params': self.model.parameters()}, {'params': self.multitask_loss_calculator.parameters(), 'weight_decay': 0}]
        self.optimizer = optimizer(params=optimizer_params, lr=lr)
    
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
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)
        
    def trainstep(self, iteration):
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            self.multitask_loss_calculator.init_lambda_weight()

        self.model.train()                   
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}

        self.optimizer.zero_grad()
                
        output = self.model(batch_in_device)
        task_losses_per_iter = []
        for task, (x, y) in output.items():
            loss_per_task = self.loss_fn(x, y)
            task_losses_per_iter.append(loss_per_task)
            self.losses_per_tasks[task].append(loss_per_task)
            _, predictions = torch.max(x.data, 1)
            print(f"Train Iteration {iteration} - Task {task} - Predictions {predictions} - Labels {y}")
            new_preds = predictions.cpu().numpy().tolist()
            self.train_preds.extend(new_preds)
            self.preds_per_tasks[task].extend(new_preds)
            new_labels = y.cpu().numpy().tolist()
            self.train_labels.extend(new_labels)
            self.labels_per_tasks[task].extend(new_labels)
        print(150*"-")

        multitask_loss = self.multitask_loss_calculator(task_losses_per_iter)

        multitask_loss.backward()
        self.optimizer.step() 

        self.train_losses_periter.append(multitask_loss.item())
        print(f'Train Iteration {iteration+1}, Loss: {multitask_loss.item():.4f}')
        print(150*"-")
        
        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            preds_check = np.array(self.train_preds[check_start:check_end])
            labels_check = np.array(self.train_labels[check_start:check_end])
            correct_check = (preds_check == labels_check).sum()
            total_check = len(preds_check)
            checkpoint_accuracy = correct_check/total_check
            checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
            print(150*"-")
            print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}, Accuracy: {checkpoint_accuracy} %")
            train_results_row = [iteration+1, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                task_i_sum = sum(self.losses_per_tasks[task][check_start:check_end])
                task_i_loss = ((task_i_sum.item())/check_num)
                print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
            print(150*"-")
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                avg_update_task_losses = []
                avg_update_task_metrics = []
                for task in range(self.num_tasks):
                    task_loss_sum = sum(self.losses_per_tasks[task][check_start:check_end])
                    task_loss = ((task_loss_sum.item())/check_num)
                    avg_update_task_losses.append(task_loss)
                    task_preds_check = np.array(self.preds_per_tasks[task][check_start:check_end])
                    task_labels_check = np.array(self.labels_per_tasks[task][check_start:check_end])
                    task_correct_check = (task_preds_check == task_labels_check).sum()
                    task_total_check = len(task_preds_check)
                    task_checkpoint_accuracy = task_correct_check/task_total_check
                    print(f'Itr {iteration+1} Task {task} Accuracy: {task_checkpoint_accuracy} %')
                    avg_update_task_metrics.append(task_checkpoint_accuracy)
                
                # Option 1: Update lambda weights with accuracy
                check_bool = True
                for task_metric in avg_update_task_metrics:
                    if task_metric == 0.0:
                        check_bool = False
                self.acc_or_loss[self.acc_or_loss_counter] = check_bool
                if self.acc_or_loss_counter == 0:
                    self.acc_or_loss_counter = 1
                elif self.acc_or_loss_counter == 1:
                    self.acc_or_loss_counter = 0
                else:
                    raise Exception("acc_or_loss_counter must be 0 or 1")

                if all(self.acc_or_loss):
                    print("All tasks have accuracy > 0.0! Updating lambda weights with accuracy")
                    self.multitask_loss_calculator.update_avg_cost(avg_update_task_metrics)
                else:
                    print("Some tasks have accuracy = 0.0! Updating lambda weights with loss")
                    self.multitask_loss_calculator.update_avg_cost(avg_update_task_losses)
                
                # Option 2: Update lambda weights with loss
                # self.multitask_loss_calculator.update_avg_cost(avg_update_task_losses)

                if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                    self.multitask_loss_calculator.increment_dwa_step()
                
        return None
        

    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)

        # if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
        #     self.multitask_loss_calculator.increment_dwa_step()
        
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
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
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

# class TrainerMTLCrossStitchTVT:
#     def __init__(
#             self, 
#             model, 
#             mtl_trainloader, 
#             mtl_validloader,
#             mtl_testloader, 
#             optimizer, 
#             loss_fn, 
#             loss_method,
#             metric_fn, 
#             num_tasks,
#             lr, 
#             model_state, 
#             csv_results_filename, 
#             iterations, 
#             checkpoint,
#             device,
#             in_media_train=False,
#             pretrained_model_path=None
#         ) -> None:

#         # Define loaders
#         self.mtl_trainloader = iter(mtl_trainloader)
#         self.mtl_validloader = mtl_validloader
#         self.mtl_testloader = mtl_testloader

#         # Initialize loss and metric functions
#         self.lr = lr
#         self.loss_fn = loss_fn
#         self.loss_method = loss_method
#         self.metric_fn = metric_fn

#         # Define device
#         self.num_tasks = num_tasks
#         self.device = device
#         self.checkpoint = checkpoint

#         # Define dependecies for dwa update
#         self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

#         # Define lists to track training 
#         self.train_losses_periter = []
#         self.valid_losses_periter = []

#         # Define lists to track evaluation
#         self.val_losses = []
#         self.val_metrics = []
#         self.min_val_loss = np.inf
#         self.max_val_acc = 0.0
#         self.val_counter = 0

#         # Pass model to device
#         if in_media_train:
#             self.model = model
#             model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
#             self.model.load_state_dict(model_checkpoint)
#             self.model = self.model.to(device)
#         else:
#             self.model = model.to(device)

#         # Initialize the loss and optimizer
#         self.dwa_steps = (iterations // (50*checkpoint))
#         self.dwa_step = 0
#         self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
#         self.optimizer = optimizer(optimizer_params, lr=lr)

#         if dwa_variables is not None:
#             self.T = dwa_variables["T"]
#             self.K = dwa_variables["K"]
#             self.fi = dwa_variables["fi"]
#             self.avg_cost = dwa_variables["avg_cost"]
#             self.lambda_weight = dwa_variables["lambda_weight"]
    
#         self.total_model_state = "/models/" + model_state + ".pth"   

#         # Initialize the csv files to save the training and validation stats
#         self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
#         train_header = ['Iteration', 'Loss']
#         with open(self.train_file_path, 'w', newline='') as csv_train:
#             train_writer = csv.writer(csv_train)
#             train_writer.writerow(train_header) 
        
#         self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
#         val_header = ['Iteration', 'Task', 'Loss', 'Metric']
#         with open(self.val_file_path, 'w', newline='') as csv_val:
#             val_writer = csv.writer(csv_val)
#             val_writer.writerow(val_header)
        
#         print("*"*100)
#         print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
#         print("*"*100)

#     def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
#         if loss_method == "average":
#             print("Average Loss")
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
            
#             dwa_variables = None

#         elif loss_method == "uncertainty_weighting":
#             print("Uncertainty Loss")
#             # Declare the log variables to optimize (param => log(σ^2))
#             log_vars = []
#             for i in range(num_tasks):
#                 log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#                 log_vars.append(log_var_i)
            
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
#             for log_var in log_vars:
#                 optimizer_params.append(log_var)
            
#             dwa_variables = None

#         elif loss_method == "automatic_weighting":
#             print("Automatic Weighted Loss")
#             # Declare the log variables to optimize (param => log(σ^2))
#             log_vars = []
#             for i in range(num_tasks):
#                 log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#                 log_vars.append(log_var_i)
            
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
#             for log_var in log_vars:
#                 optimizer_params.append(log_var)
            
#             dwa_variables = None

#         elif loss_method == "revised_uncertainty_weighting":
#             print("RUW Loss")
#             # Declare the log variables to optimize (param => log(σ^2))
#             log_vars = []
#             for i in range(num_tasks):
#                 log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#                 log_vars.append(log_var_i)
            
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
#             for log_var in log_vars:
#                 optimizer_params.append(log_var)
            
#             dwa_variables = None

#         elif loss_method == "restrained_revised_uncertainty_weighting":
#             print("RRUW Loss")
#             fi = 2
#             # Declare the log variables to optimize (param => log(σ^2))
#             log_vars = []
#             for i in range(num_tasks):
#                 log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#                 log_vars.append(log_var_i)
            
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
#             for log_var in log_vars:
#                 optimizer_params.append(log_var)
            
#             dwa_variables = None

#         elif loss_method == "dynamic_weight_average":
#             log_vars = None
#             print("Dynamic Weight Average Loss")
            
#             #optimizer_params = [{'params': model.parameters()}]
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
            
#             # Declare variables for dynamic weight averaging
#             T = 2 
#             K = num_tasks
#             fi = 2
#             avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
#             lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

#             dwa_variables = {
#                 "T": T,
#                 "K": K,
#                 "fi": fi,
#                 "avg_cost": avg_cost,
#                 "lambda_weight": lambda_weight
#             }

#         elif loss_method == "rruw_dwa":
#             print("RRUW_DWA Loss")
#             # Declare the log variables to optimize (param => log(σ^2))
#             log_vars = []
#             for i in range(num_tasks):
#                 log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#                 log_vars.append(log_var_i)
            
#             #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
#             for log_var in log_vars:
#                 optimizer_params.append(log_var)

#             # Declare variables for dynamic weight averaging
#             T = 2 
#             K = num_tasks
#             fi = 2
#             avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
#             lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

#             dwa_variables = {
#                 "T": T,
#                 "K": K,
#                 "fi": fi,
#                 "avg_cost": avg_cost,
#                 "lambda_weight": lambda_weight
#             }

#         else:
#             print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
#         return log_vars, optimizer_params, dwa_variables
        
#     def trainstep(self, iteration):
#         ######################################################################################################################
#         ###                            Dynamic Weight Average Update Parameters                                            ###
#         ######################################################################################################################
#         if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
#             index = self.dwa_step
#             if index == 0 or index == 1:
#                 self.lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
#             else:
#                 wk_t_1_all = []
#                 sum_exp_wk_t_1 = 0
#                 for task in range(self.num_tasks):
#                     wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
#                     wk_t_1_all.append(wk_t_1)
#                     sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
                
#                 for task in range(self.num_tasks):
#                     self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        
#         ######################################################################################################################
#         ###                                          Training Method                                                       ###
#         ######################################################################################################################
#         self.model.train()                   
        
#         batch = next(self.mtl_trainloader)
#         batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}

#         self.optimizer.zero_grad()
                
#         # sample_losses_per_task = []
#         # for task, (x, y) in batch_in_device.items():
#         #     out, task = self.model((x, task))
#         #     sample_loss_per_task = self.loss_fn(out, y)
#         #     sample_losses_per_task.append(sample_loss_per_task)
#         #     self.sgd_losses_per_tasks_per_sgd_sample[task].append(sample_loss_per_task)
        
#         output = self.model(batch_in_device)
#         sample_losses_per_task = []
#         for task, (x, y) in output.items():
#             sample_loss_per_task = self.loss_fn(x, y)
#             sample_losses_per_task.append(sample_loss_per_task)
#             self.sgd_losses_per_tasks_per_sgd_sample[task].append(sample_loss_per_task)
#             _, predictions = torch.max(x.data, 1)
#             print(f"Train Iteration {iteration} - Task {task} - Predictions {predictions} - Labels {y}")

#         multitask_loss = get_multitask_loss(
#             loss_method=self.loss_method, 
#             num_tasks=self.num_tasks, 
#             task_losses_per_sample=sample_losses_per_task, 
#             log_vars=self.log_vars, 
#             lambda_weight=self.lambda_weight, 
#             dwa_step=self.dwa_step, 
#             fi=self.fi
#         )

#         multitask_loss.backward()
#         self.optimizer.step() 

#         self.train_losses_periter.append(multitask_loss.item())

#         if iteration % self.checkpoint == 0 and iteration != 0:
#             check_start = (iteration-self.checkpoint)
#             check_end = iteration
#             check_num = self.checkpoint
#             checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
#             print(150*"-")
#             print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}")
#             train_results_row = [iteration+1, checkpoint_loss]
#             with open(self.train_file_path, 'a', newline='') as csv_train:
#                 train_writer = csv.writer(csv_train)
#                 train_writer.writerow(train_results_row)
#             for task in range(self.num_tasks):
#                 task_i_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
#                 task_i_loss = ((task_i_sum.item())/check_num)
#                 print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
#             print(150*"-")
#             #___________________ sgd update dwa parameters ___________________#
#             if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
#                 for task in range(self.num_tasks):
#                     task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
#                     task_loss = ((task_loss_sum.item())/check_num)
#                     self.avg_cost[self.dwa_step, task] = task_loss
                
#         return None
        

#     def evaluation(self, iteration):
#         print("*"*100)
#         print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
#         print("*"*100)

#         #TODO: DATE 1001 : Decide wether to update dwa step here or in each checkpoint?
#         self.dwa_step += 1
        
#         self.model.eval()

#         all_predictions, all_labels = [], []
#         total_predictions, correct = 0, 0

#         total_loss_all = []
#         loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

#         total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
#         correct_per_task = [0 for _ in range(0,self.num_tasks)]
#         with torch.no_grad():
#             for idx, batch in enumerate(self.mtl_validloader):
#                 batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
#                 output = self.model(batch_in_device)
#                 outputs = list(output.items())
#                 assert len(outputs) == 1 , "only one task is allowed in evaluation"
#                 task, (inputs, labels) = outputs[0]
#                 task_loss = self.loss_fn(inputs, labels)
#                 total_loss_all.append(task_loss.cpu())
#                 loss_per_task_all[task].append(task_loss.cpu())
#                 _, task_predictions = torch.max(inputs.data, 1)
#                 total_predictions += labels.size(0)
#                 correct += (task_predictions == labels).sum().item()
#                 total_predictions_per_task[task] += labels.size(0)
#                 correct_per_task[task] += (task_predictions == labels).sum().item()
#                 all_predictions.append(task_predictions.cpu().numpy().tolist())
#                 all_labels.append(labels.cpu().numpy().tolist())
#                 print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
#         accuracy_ = correct / total_predictions
#         accuracy = np.round(accuracy_*100, 2)
#         accuracy_per_task = []
#         for task in range(self.num_tasks):
#             accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
#             accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
#             accuracy_per_task.append(accuracy_per_task_helper) 
        
#         total_loss = np.round(np.mean(total_loss_all), 4)
#         loss_per_task = []
#         for task in range(self.num_tasks):
#             loss_per_task_mean = np.mean(loss_per_task_all[task])
#             loss_per_task_helper = np.round(loss_per_task_mean, 4)
#             loss_per_task.append(loss_per_task_helper)     
       
#         val_results_row = [iteration+1, "ALL", total_loss, accuracy]
#         with open(self.val_file_path, 'a', newline='') as csv_val:
#             val_writer = csv.writer(csv_val)
#             val_writer.writerow(val_results_row)
#         print(f"Iteration {iteration+1}, Test loss: {total_loss}, Accuracy: {accuracy} %")
        
#         for task in range(0,self.num_tasks):
#             val_results_row = [iteration+1, task, loss_per_task[task], accuracy_per_task[task]]
#             with open(self.val_file_path, 'a', newline='') as csv_val:
#                 val_writer = csv.writer(csv_val)
#                 val_writer.writerow(val_results_row)
#             print(f"Iteration {iteration+1}, Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
#         print(100*'-')

#         self.val_losses.append(total_loss)
#         self.val_metrics.append(accuracy)
        
#         # if self.val_losses[self.val_counter] < self.min_val_loss:
#         #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
#         #     self.min_val_loss = self.val_losses[self.val_counter]
#         #     if "DONT SAVE" not in self.total_model_state:
#         #         torch.save(self.model.state_dict(), self.total_model_state)

#         if self.val_metrics[self.val_counter] > self.max_val_acc:
#             print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
#             self.max_val_acc = self.val_metrics[self.val_counter]
#             if "DONT SAVE" not in self.total_model_state:
#                 torch.save(self.model.state_dict(), self.total_model_state)

#         self.val_counter += 1
        
#         print("*"*100)
#         print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
#         print("*"*100)
#         return None
    
#     def inference(self):
#         self.model.eval()

#         all_predictions, all_labels = [], []
#         total_predictions, correct = 0, 0

#         total_loss_all = []
#         loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

#         total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
#         correct_per_task = [0 for _ in range(0,self.num_tasks)]
#         with torch.no_grad():
#             for idx, batch in enumerate(self.mtl_testloader):
#                 batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
#                 output = self.model(batch_in_device)
#                 outputs = list(output.items())
#                 assert len(outputs) == 1 , "only one task is allowed in evaluation"
#                 task, (inputs, labels) = outputs[0]
#                 task_loss = self.loss_fn(inputs, labels)
#                 total_loss_all.append(task_loss.cpu())
#                 loss_per_task_all[task].append(task_loss.cpu())
#                 _, task_predictions = torch.max(inputs.data, 1)
#                 total_predictions += labels.size(0)
#                 correct += (task_predictions == labels).sum().item()
#                 total_predictions_per_task[task] += labels.size(0)
#                 correct_per_task[task] += (task_predictions == labels).sum().item()
#                 all_predictions.append(task_predictions.cpu().numpy().tolist())
#                 all_labels.append(labels.cpu().numpy().tolist())
#                 print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
#         accuracy_ = correct / total_predictions
#         accuracy = np.round(accuracy_*100, 2)
#         accuracy_per_task = []
#         for task in range(self.num_tasks):
#             accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
#             accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
#             accuracy_per_task.append(accuracy_per_task_helper) 
        
#         total_loss = np.round(np.mean(total_loss_all), 4)
#         loss_per_task = []
#         for task in range(self.num_tasks):
#             loss_per_task_mean = np.mean(loss_per_task_all[task])
#             loss_per_task_helper = np.round(loss_per_task_mean, 4)
#             loss_per_task.append(loss_per_task_helper)     
       
#         val_results_row = ["inference", "ALL", total_loss, accuracy]
#         with open(self.val_file_path, 'a', newline='') as csv_val:
#             val_writer = csv.writer(csv_val)
#             val_writer.writerow(val_results_row)
#         print(f"Test loss: {total_loss}, Accuracy: {accuracy} %")
        
#         for task in range(0,self.num_tasks):
#             val_results_row = ["inference", task, loss_per_task[task], accuracy_per_task[task]]
#             with open(self.val_file_path, 'a', newline='') as csv_val:
#                 val_writer = csv.writer(csv_val)
#                 val_writer.writerow(val_results_row)
#             print(f"Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
#         print(100*'-')

#         return None

################################################################################################################################################################
###                                        Multitask Model Train Validation Loop with Cross Stich Sharing TVT                                        ### end ###
################################################################################################################################################################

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

