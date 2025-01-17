from collections import defaultdict
import csv
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from dataloaders.multitask.task_routing import get_routing_probs, task_routing_apply, learned_task_routing_apply 
from utils.mtl_loss_methods import get_multitask_loss, get_multitask_loss_method
from utils.utils import extract_predictions_and_labels, save_confusion_matrix
import pandas as pd 

def taskbatch_to_device(batch, device):
    return {k: (x.to(device), y.to(device)) for k, (x, y) in batch.items()}

def entropy(probs):
    return -(probs * probs.log()).sum(-1)

def model_entropy(model):
    probs = get_routing_probs(model)
    ent = [entropy(p) for p in probs]
    if ent:
        return torch.cat(ent).mean().item()
    else:
        return float('nan')

def reset_parameters(mod):
    if hasattr(mod, 'reset_parameters'):
        mod.reset_parameters()

def accuracy(logits, y, *args, **kwargs):
    return (logits.argmax(1) == y).to(torch.float32)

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
            lr_scheduler="NoLRS",
            in_media_train=False,
            pretrained_model_path=None
        ) -> None:

        if in_media_train == "False":
            in_media_train = False
        elif in_media_train == "True":
            in_media_train = True
        else:
            raise Exception("in_media_train must be either True or False")
        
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

        self.multitask_loss_calculator = get_multitask_loss_method(
            loss_method=loss_method, 
            num_tasks=num_tasks, 
            dwa_step=0, 
            # dwa_steps=(iterations // (50*checkpoint)), 
            dwa_steps=(iterations // checkpoint), 
            T=2, 
            K=num_tasks, 
            fi=2,
        )

        optimizer_params = [{'params': self.model.parameters()}, {'params': self.multitask_loss_calculator.parameters(), 'weight_decay': 0}]
        # self.optimizer = optimizer(params=optimizer_params, lr=lr)
        if (optimizer == 'SGD'): 
            # 5e-4
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.sgd_lr, momentum=0.9, weight_decay=1e-3)                       # for SGD
        elif (optimizer == 'Adam'): 
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.sgd_lr, weight_decay=5e-4)                                    # for Adam
        else:
            print("Wrong optimizer")
        
        ## Declare LR scheduler
        self.lr_scheduler = lr_scheduler
        if lr_scheduler == "ReduceLROnPlateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=self.optimizer, mode='min', factor=0.1, patience=4)
        elif lr_scheduler == "StepLR":
            self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer=self.optimizer, step_size=4000, gamma=0.5)  
        elif lr_scheduler == "MultiStepLR":
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=self.optimizer, milestones=[10000,30000,70000], gamma=0.1) 
        else:
            print("No Scheduler declared")

        self.total_model_state = "/models/" + model_state + ".pth"   
        self.csv_results_filename = csv_results_filename

        if not in_media_train:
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
            
            self.model_saves_count = 0
            self.track_model_saves = "/training_stats/" + csv_results_filename + '_model_saves.csv'
            model_saves = ['Iteration', 'Checkpoint']
            with open(self.track_model_saves, 'w', newline='') as csv_model_saves:
                model_saves_writer = csv.writer(csv_model_saves)
                model_saves_writer.writerow(model_saves)
                    
        else:
            self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
            self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
            self.track_model_saves = "/training_stats/" + csv_results_filename + '_model_saves.csv'

            # Open the CSV file and read its contents
            last_iteration = 0
            try:
                with open(self.track_model_saves, 'r') as csv_model_saves:
                    model_saves_reader = csv.reader(csv_model_saves)
                    # Skip the header row
                    next(model_saves_reader)
                    # Iterate through the rows to find the last one
                    for row in model_saves_reader:
                        last_iteration = int(row[0])  # Assuming "Iteration" is the first column
            except FileNotFoundError:
                print(f"File not found: {self.track_model_saves}")
            except Exception as e:
                print(f"An error occurred: {e}")

            # Print or use the last iteration value
            if last_iteration is not None:
                self.model_saves_count = last_iteration
                print(f"Last iteration: {last_iteration}")
            else:
                print("No data found in the 'Iteration' column.")

            self.class_acc_file_path = []
            for task in range(self.num_tasks):
                self.class_acc_file_path.append("/dumps/per_class_accs/" + csv_results_filename + '_per_class_accuracy_task_' + str(task) + '.csv')
                class_acc_header = ['Batch', 'Sample', 'Predictions', 'Labels']
                with open(self.class_acc_file_path[task], 'w', newline='') as csv_class_acc:
                    class_acc_writer = csv.writer(csv_class_acc)
                    class_acc_writer.writerow(class_acc_header)
            
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)
        
    def trainstep(self, iteration):
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "dwa_lws":
            self.multitask_loss_calculator.init_lambda_weight()

        ######################################################################################################################
        ###                                         NES OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################
        if self.loss_method == "dwa_lws" or self.loss_method == "automatic_lws":
            self.multitask_loss_calculator.change_nes_or_sgd()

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
                _, predictions = torch.max(out.data, 1)
                print(f"Iteration: {iteration}, nes sample: {nes_sample}, Task {task}, Predictions: {predictions}, Labels: {y}")
            nes_sample_loss = self.multitask_loss_calculator(nes_sample_losses_per_tasks)
            print(f'Iteration: {iteration}, NES Loss: {nes_sample_loss}')
            print(150*"-")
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
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "dwa_lws":
                nes_avg_cost_task_losses = []
                for task in range(self.num_tasks):
                    task_i_sum = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])
                    nes_task_loss = task_i_sum / check_num
                    #nes_task_loss = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])/check_num
                    nes_avg_cost_task_losses.append(nes_task_loss)
                    print(f"Iteration {iteration+1} Task {task} NES loss: {nes_task_loss:.4f}")
                self.multitask_loss_calculator.update_nes_avg_cost(nes_avg_cost_task_losses)
                print(150*"~")
        
        ######################################################################################################################
        ###                                         SGD OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################
        if self.loss_method == "dwa_lws" or self.loss_method == "automatic_lws":
            self.multitask_loss_calculator.change_nes_or_sgd()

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
                _, predictions = torch.max(out.data, 1)
                print(f"Iteration: {iteration}, sgd sample: {sgd_sample}, Task {task}, Predictions: {predictions}, Labels: {y}")
            sgd_sample_multitask_loss = self.multitask_loss_calculator(sgd_sample_losses_per_task)
            sgd_sample_multitask_loss.backward()
            print(f'Iteration: {iteration}, SGD Loss: {sgd_sample_multitask_loss}')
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
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "dwa_lws":
                sgd_avg_cost_task_losses = []
                for task in range(self.num_tasks):
                    sgd_task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    sgd_task_loss = ((sgd_task_loss_sum.item())/check_num)
                    sgd_avg_cost_task_losses.append(sgd_task_loss)
                    print(f"Iteration {iteration+1} Task {task} Train loss: {sgd_task_loss:.4f}")
                self.multitask_loss_calculator.update_sgd_avg_cost(sgd_avg_cost_task_losses)
                print(150*"~")
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "dwa_lws":
                self.multitask_loss_calculator.increment_dwa_step()

        if self.lr_scheduler == "StepLR" or self.lr_scheduler == "MultiStepLR":
            self.scheduler.step()
                
        return None
     
    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)

        # if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
        #     self.multitask_loss_calculator.increment_dwa_step()
        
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
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)
        return None
    
    def inference(self):
        self.model.eval()

        torch.save(self.model.state_dict(), self.total_model_state)

        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        
        self.predictions_per_tasks = [[] for _ in range(0,self.num_tasks)]
        self.labels_per_tasks = [[] for _ in range(0,self.num_tasks)]
        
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
                self.predictions_per_tasks[task].append(task_predictions.cpu().numpy().tolist())
                self.labels_per_tasks[task].append(labels.cpu().numpy().tolist())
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
        
        # for task in range(self.num_tasks):
        #     for batch_i in range(len(self.predictions_per_tasks[task])):
        #         # print(f"all_predictions[{i}]: {all_predictions[i]}")
        #         # print(f"all_labels[{i}]: {all_labels[i]}")
        #         # print(100*"-")
        #         for sample_i in range(len(self.predictions_per_tasks[task][batch_i])):
        #             eval_results_row = [f"Batch {batch_i}", f"Sample {sample_i}", self.predictions_per_tasks[task][batch_i][sample_i], self.labels_per_tasks[task][batch_i][sample_i]]
        #             with open(self.class_acc_file_path[task], 'a', newline='') as csv_eval:
        #                 eval_writer = csv.writer(csv_eval)
        #                 eval_writer.writerow(eval_results_row)
        return None
    
    def save_the_model(self):
        torch.save(self.model.state_dict(), self.total_model_state)
        self.model_saves_count += 1
        model_saves = [self.model_saves_count, 1000]
        with open(self.track_model_saves, 'a', newline='') as csv_model_saves:
            model_saves_writer = csv.writer(csv_model_saves)
            model_saves_writer.writerow(model_saves)
        print("Saved the model successfully!",self.model_saves_count)
        return None
    
    def get_per_class_acc(self):
        for task in range(self.num_tasks):
            for batch_i in range(len(self.predictions_per_tasks[task])):
                # print(f"all_predictions[{i}]: {all_predictions[i]}")
                # print(f"all_labels[{i}]: {all_labels[i]}")
                # print(100*"-")
                for sample_i in range(len(self.predictions_per_tasks[task][batch_i])):
                    eval_results_row = [f"Batch {batch_i}", f"Sample {sample_i}", self.predictions_per_tasks[task][batch_i][sample_i], self.labels_per_tasks[task][batch_i][sample_i]]
                    with open(self.class_acc_file_path[task], 'a', newline='') as csv_eval:
                        eval_writer = csv.writer(csv_eval)
                        eval_writer.writerow(eval_results_row)
        return None
    
    def load_data_n_show_confusion_matrix(self, class_names_per_tasks):
        for task in range(self.num_tasks):
            predictions, labels = extract_predictions_and_labels(self.class_acc_file_path[task])
            results_matrix = confusion_matrix(labels, predictions)
            # save the confusion matrix
            conf_matrix_file_path = "/dumps/confusion_matrix/" + self.csv_results_filename + '_confusion_matrix_' + str(task) + '.png'
            save_confusion_matrix(results_matrix, class_names_per_tasks[task], conf_matrix_file_path)
            
            # # rank the classes
            # class_accuracies = np.diag(results_matrix) / np.sum(results_matrix, axis=1)
            # most_predicted_labels = np.argsort(results_matrix, axis=1)[:, :-1][:, ::-1]
            
            # # df_new = pd.DataFrame({
            # #     'Rank Classes': np.arange(len(class_accuracies)) + 1,
            # #     'Class': np.arange(len(class_accuracies)),
            # #     'Accuracy': class_accuracies,
            # #     '2nd Most predicted label': most_predicted_labels[:, 0],
            # #     '3rd Most predicted label': most_predicted_labels[:, 1],
            # #     '4th Most predicted label': most_predicted_labels[:, 2],
            # #     '5th Most predicted label': most_predicted_labels[:, 3],
            # # })
            # df_new = pd.DataFrame({
            #     'Class': np.arange(len(class_accuracies)),
            #     'Accuracy': class_accuracies,
            #     '2nd Most predicted label': most_predicted_labels[:, 0],
            #     '3rd Most predicted label': most_predicted_labels[:, 1],
            #     '4th Most predicted label': most_predicted_labels[:, 2],
            #     '5th Most predicted label': most_predicted_labels[:, 3],
            # })

            # # Sort by accuracy and reset the index
            # df_new = df_new.sort_values(by='Accuracy', ascending=False).reset_index(drop=True)

            # Get the total number of classes
            num_classes = len(results_matrix)

            # Initialize lists to store results
            class_names = []
            accuracies = []
            top_predictions = {i: [] for i in range(5)}

            # Iterate over each class
            for i in range(num_classes):
                # Calculate accuracy for the current class
                class_total = sum(results_matrix[i])
                class_correct = results_matrix[i][i]
                accuracy = class_correct / class_total if class_total > 0 else 0

                # Store class name and accuracy
                class_names.append(i)
                accuracies.append(accuracy)

                # Find top predicted labels for the current class
                sorted_indices = sorted(range(num_classes), key=lambda x: results_matrix[i][x], reverse=True)
                top_labels = [idx for idx in sorted_indices[:5]]
                top_predictions[i] = top_labels

            # Create a DataFrame
            data = {
                "Class": class_names,
                "Accuracy": accuracies,
                "1st Most predicted label": [top_predictions[i][0] for i in range(num_classes)],
                "2nd Most predicted label": [top_predictions[i][1] for i in range(num_classes)],
                "3rd Most predicted label": [top_predictions[i][2] for i in range(num_classes)],
                "4th Most predicted label": [top_predictions[i][3] for i in range(num_classes)],
                "5th Most predicted label": [top_predictions[i][4] for i in range(num_classes)]
            }

            df = pd.DataFrame(data)

            # Sort DataFrame by accuracy in descending order
            df_new = df.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)

            # Step 6: Write the DataFrame to a new CSV file
            outlier_file_path = "/dumps/outliers/" + self.csv_results_filename + '_outliers_' + str(task) + '.csv'
            df_new.to_csv(outlier_file_path, index=False)
        return None

# class TrainerMTLLWSCustomTVT:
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
#             nes_samples, 
#             nes_lr,  
#             sgd_samples, 
#             sgd_lr, 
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

#         # Define NES and SGD parameters
#         self.nes_samples = nes_samples
#         self.nes_lr = nes_lr
#         self.sgd_samples = sgd_samples
#         self.sgd_lr = sgd_lr

#         # Initialize loss and metric functions
#         self.loss_fn = loss_fn
#         self.loss_method = loss_method
#         self.metric_fn = metric_fn

#         # Define device
#         self.num_tasks = num_tasks
#         self.device = device
#         self.checkpoint = checkpoint

#         # Define dependecies for dwa update
#         self.nes_losses_per_tasks_per_nes_sample = [[] for _ in range(0,self.num_tasks)]
#         self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

#         # Define lists to track training 
#         self.nes_losses_periter = []
#         self.sgd_losses_periter = []
#         self.valid_losses_periter = []

#         # Define lists to track evaluation
#         self.val_losses = []
#         self.val_metrics = []
#         self.val_entropies = []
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
#         self.optimizer = optimizer(optimizer_params, lr=sgd_lr)

#         if dwa_variables is not None:
#             self.T = dwa_variables["T"]
#             self.K = dwa_variables["K"]
#             self.fi = dwa_variables["fi"]
#             self.nes_avg_cost = dwa_variables["nes_avg_cost"]
#             self.nes_lambda_weight = dwa_variables["nes_lambda_weight"]
#             self.sgd_avg_cost = dwa_variables["sgd_avg_cost"]
#             self.sgd_lambda_weight = dwa_variables["sgd_lambda_weight"]
    
#         self.total_model_state = "/models/" + model_state + ".pth"   

#         # Initialize the csv files to save the training and validation stats
#         self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
#         train_header = ['Iteration', 'Type', 'Loss']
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
#             print("Dynamic Weight Average Loss")
#             log_vars = None
#             #optimizer_params = [{'params': model.parameters()}]
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
            
#             # Declare variables for dynamic weight averaging
#             T = 2 
#             K = num_tasks
#             fi = 1
#             nes_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
#             nes_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
#             sgd_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
#             sgd_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

#             dwa_variables = {
#                 "T": T,
#                 "K": K,
#                 "fi": fi,
#                 "nes_avg_cost": nes_avg_cost,
#                 "nes_lambda_weight": nes_lambda_weight,
#                 "sgd_avg_cost": sgd_avg_cost,
#                 "sgd_lambda_weight": sgd_lambda_weight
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
#             nes_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
#             nes_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)
#             sgd_avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
#             sgd_lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

#             dwa_variables = {
#                 "T": T,
#                 "K": K,
#                 "fi": fi,
#                 "nes_avg_cost": nes_avg_cost,
#                 "nes_lambda_weight": nes_lambda_weight,
#                 "sgd_avg_cost": sgd_avg_cost,
#                 "sgd_lambda_weight": sgd_lambda_weight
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
#                 self.nes_lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
#                 self.sgd_lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
#             else:
#                 nes_wk_t_1_all, sgd_wk_t_1_all = [], []
#                 nes_sum_exp_wk_t_1, sgd_sum_exp_wk_t_1 = 0, 0
#                 for task in range(self.num_tasks):
#                     nes_wk_t_1 = self.nes_avg_cost[index - 1, task] / self.nes_avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
#                     nes_wk_t_1_all.append(nes_wk_t_1)
#                     nes_sum_exp_wk_t_1 += torch.exp(nes_wk_t_1 / self.T)
#                     sgd_wk_t_1 = self.sgd_avg_cost[index - 1, task] / self.sgd_avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
#                     sgd_wk_t_1_all.append(sgd_wk_t_1)
#                     sgd_sum_exp_wk_t_1 += torch.exp(sgd_wk_t_1 / self.T)
                
#                 for task in range(self.num_tasks):
#                     self.nes_lambda_weight[task, index] = ( self.K * torch.exp(nes_wk_t_1_all[task] / self.T) ) / nes_sum_exp_wk_t_1
#                     self.sgd_lambda_weight[task, index] = ( self.K * torch.exp(sgd_wk_t_1_all[task] / self.T) ) / sgd_sum_exp_wk_t_1

#         ######################################################################################################################
#         ###                                         NES OPTIMIZER UPDATE                                                   ###
#         ######################################################################################################################
#         self.model.eval()
#         learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())
        
#         batch = next(self.mtl_trainloader)
#         batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
#         nes_samples_losses = []
#         for nes_sample in range(self.nes_samples):
#             learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
#             nes_sample_losses_per_tasks = []
#             for task, (x, y) in batch_in_device.items():
#                 batch_size, channels, frames, height, width = x.size()
#                 with torch.set_grad_enabled(mode=False):
#                     out, task = self.model((x, task))
#                     nes_sample_loss_per_task = self.loss_fn(out, y)                                             # reduction mean tensor(LOSS_VALUE, grad_fn=<NllLossBackward0>)                               
#                 nes_sample_losses_per_tasks.append(nes_sample_loss_per_task.detach())                           # adds a tensor of size [] (has the task's loss value) to the list
#                 self.nes_losses_per_tasks_per_nes_sample[task].append(nes_sample_loss_per_task.detach())
#             nes_sample_loss = get_multitask_loss(
#                 loss_method=self.loss_method, 
#                 num_tasks=self.num_tasks, 
#                 task_losses_per_sample=nes_sample_losses_per_tasks, 
#                 log_vars=self.log_vars, 
#                 lambda_weight=self.nes_lambda_weight, 
#                 dwa_step=self.dwa_step, 
#                 fi=self.fi
#             )
#             nes_samples_losses.append(nes_sample_loss)           
        
#         nes_samples_losses_stacked = torch.stack(nes_samples_losses) # nested_samples_losses_stacked : torch.Size([nes_samples])
        
#         descending_ranks = nes_samples_losses_stacked.argsort(descending=True).argsort()
#         utilities = descending_ranks.to(torch.float32) / (descending_ranks.size(0) - 1) * 2 - 1
#         learned_task_routing_apply(self.model, lambda m: m.update_routing_probs(utilities, self.nes_lr, p_min=0.001))

#         nes_samples_losses_stacked_mean = nes_samples_losses_stacked.mean() # nes_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
#         self.nes_losses_periter.append(nes_samples_losses_stacked_mean.item())

#         if iteration % self.checkpoint == 0 and iteration != 0:
#             check_start = (iteration-self.checkpoint)
#             check_end = iteration
#             check_num = self.checkpoint
#             checkpoint_loss = sum(self.nes_losses_periter[check_start:check_end])/check_num
#             print(f"Iteration {iteration+1}, NES Loss: {checkpoint_loss:.4f}")
#             train_results_row = [iteration+1, 'NES', checkpoint_loss]
#             with open(self.train_file_path, 'a', newline='') as csv_train:
#                 train_writer = csv.writer(csv_train)
#                 train_writer.writerow(train_results_row)
#             #___________________ nes update dwa parameters ___________________#
#             if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
#                 for task in range(self.num_tasks):
#                     task_i_sum = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])
#                     nes_task_loss = task_i_sum / check_num
#                     #nes_task_loss = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])/check_num
#                     self.nes_avg_cost[self.dwa_step, task] = nes_task_loss
#                     print(f"Iteration {iteration+1} Task {task} NES loss: {nes_task_loss:.4f}")
#                 print(150*"-")
        
#         ######################################################################################################################
#         ###                                         SGD OPTIMIZER UPDATE                                                   ###
#         ######################################################################################################################

#         self.optimizer.zero_grad()
#         self.model.train()
#         learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
#         batch = next(self.mtl_trainloader)
#         batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
#         sgd_samples_losses = []
#         for sgd_sample in range(self.sgd_samples):
#             learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
#             sgd_sample_losses_per_task = []
#             for task, (x, y) in batch_in_device.items():
#                 batch_size, channels, frames, height, width = x.size()
#                 with torch.set_grad_enabled(mode=True):
#                     out, task = self.model((x, task))
#                     sgd_sample_loss_per_task = self.loss_fn(out, y)                                     # reduction mean tensor(LOSS_VALUE, grad_fn=<NllLossBackward0>)
#                 sgd_sample_losses_per_task.append(sgd_sample_loss_per_task)
#                 self.sgd_losses_per_tasks_per_sgd_sample[task].append(sgd_sample_loss_per_task)
            
#             sgd_sample_multitask_loss = get_multitask_loss(
#                 loss_method=self.loss_method, 
#                 num_tasks=self.num_tasks, 
#                 task_losses_per_sample=sgd_sample_losses_per_task, 
#                 log_vars=self.log_vars, 
#                 lambda_weight=self.sgd_lambda_weight, 
#                 dwa_step=self.dwa_step, 
#                 fi=self.fi
#             )
#             sgd_sample_multitask_loss.backward()
#             sgd_samples_losses.append(sgd_sample_multitask_loss.detach()) # sgd_samples_losses : list of torch.Size([]
#             #sgd_samples_losses.append(sgd_sample_multitask_loss) # sgd_samples_losses : list of torch.Size([]


#         task_routing_apply(self.model, lambda m: m.normalize_weight_gradients(self.num_tasks, self.sgd_samples))
#         self.optimizer.step() 
        
#         sgd_samples_losses_stacked = torch.stack(sgd_samples_losses) # sgd_samples_losses_stacked : torch.Size([sgd_samples])
#         sgd_samples_losses_stacked_mean = sgd_samples_losses_stacked.mean() # sgd_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
#         self.sgd_losses_periter.append(sgd_samples_losses_stacked_mean.item())

#         if iteration % self.checkpoint == 0 and iteration != 0:
#             check_start = (iteration-self.checkpoint)
#             check_end = iteration
#             check_num = self.checkpoint
#             checkpoint_loss = sum(self.sgd_losses_periter[check_start:check_end])/check_num
#             print(f"Iteration {iteration+1}, SGD Loss: {checkpoint_loss:.4f}")
#             train_results_row = [iteration+1, 'SGD', checkpoint_loss]
#             with open(self.train_file_path, 'a', newline='') as csv_train:
#                 train_writer = csv.writer(csv_train)
#                 train_writer.writerow(train_results_row)
#             #___________________ sgd update dwa parameters ___________________#
#             if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
#                 for task in range(self.num_tasks):
#                     sgd_task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
#                     sgd_task_loss = ((sgd_task_loss_sum.item())/check_num)
#                     self.sgd_avg_cost[self.dwa_step, task] = sgd_task_loss
#                     print(f"Iteration {iteration+1} Task {task} Train loss: {sgd_task_loss:.4f}")
#                 print(150*"-")

#         return None
        

#     def evaluation(self, iteration):
#         print("*"*100)
#         print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
#         print("*"*100)

#         self.dwa_step += 1
        
#         self.model.eval()
#         learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())

#         all_predictions, all_labels = [], []
#         total_predictions, correct = 0, 0

#         total_loss_all = []
#         loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

#         total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
#         correct_per_task = [0 for _ in range(0,self.num_tasks)]
#         with torch.no_grad():
#             for idx, batch in enumerate(self.mtl_validloader):
#                 assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
#                 assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
#                 task = list(batch.keys())[0]
#                 inputs, labels = list(batch.values())[0]
#                 inputs, labels = inputs.to(self.device), labels.to(self.device)
#                 out, task = self.model((inputs, task))
#                 task_loss = self.loss_fn(out, labels)
#                 total_loss_all.append(task_loss.cpu())
#                 loss_per_task_all[task].append(task_loss.cpu())
#                 _, task_predictions = torch.max(out.data, 1)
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

#         # if self.val_losses[self.val_counter] < self.min_val_loss:
#         #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
#         #     self.min_val_loss = self.val_losses[self.val_counter]
#         #     if "DONT SAVE" not in self.total_model_state:
#         #         torch.save(self.model.state_dict(), self.total_model_state)

#         self.val_metrics.append(accuracy)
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
#         learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())

#         all_predictions, all_labels = [], []
#         total_predictions, correct = 0, 0

#         total_loss_all = []
#         loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

#         total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
#         correct_per_task = [0 for _ in range(0,self.num_tasks)]
#         with torch.no_grad():
#             for idx, batch in enumerate(self.mtl_validloader):
#                 assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
#                 assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
#                 task = list(batch.keys())[0]
#                 inputs, labels = list(batch.values())[0]
#                 inputs, labels = inputs.to(self.device), labels.to(self.device)
#                 out, task = self.model((inputs, task))
#                 task_loss = self.loss_fn(out, labels)
#                 total_loss_all.append(task_loss.cpu())
#                 loss_per_task_all[task].append(task_loss.cpu())
#                 _, task_predictions = torch.max(out.data, 1)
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
        
#         val_results_row = ["Inference", "ALL", total_loss, accuracy]
#         with open(self.val_file_path, 'a', newline='') as csv_val:
#             val_writer = csv.writer(csv_val)
#             val_writer.writerow(val_results_row)
#         print(f"Test loss: {total_loss}, Accuracy: {accuracy} %")
        
#         for task in range(0,self.num_tasks):
#             val_results_row = ["Inference", task, loss_per_task[task], accuracy_per_task[task]]
#             with open(self.val_file_path, 'a', newline='') as csv_val:
#                 val_writer = csv.writer(csv_val)
#                 val_writer.writerow(val_results_row)
#             print(f"Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
#         print(100*'-')
        
#         return None
         
        
################################################################################################################################################################
###                  Multitask Model Train Validation Loop with Learned Weight Sharing Different Multitask Loss Calculation Methods TVT              ### end ###
################################################################################################################################################################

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

