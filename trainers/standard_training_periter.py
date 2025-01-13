from copy import copy
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm
from typing import Tuple, List
from torch.utils.data import Dataset, DataLoader
import torch.nn.parallel
import torch.distributed as dist

class TrainerBaseline:
    def __init__(
            self,
            model, 
            train_loader, 
            valid_loader,
            test_loader, 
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
            device,
            in_media_train=False,
            pretrained_model_path=None
        ) -> None:
        
        if in_media_train == "False":
            in_media_train = False
        elif in_media_train == "True":
            in_media_train = True
        else:
            raise Exception("in_media_train must be either True or False")
        
        # assert (model.num_classes -1) == train_loader.dataset.get_max_label(), f"ERROR 505 : Model num_classes {model.num_classes} must match train_loader num_classes {train_loader.dataset.get_max_label()}"
        # assert (model.num_classes -1) == valid_loader.dataset.get_max_label(), f"ERROR 505 : Model num_classes {model.num_classes} must match val_loader num_classes {valid_loader.dataset.get_max_label()}"
        # assert (model.num_classes -1) == test_loader.dataset.get_max_label(), f"ERROR 505 : Model num_classes {model.num_classes} must match val_loader num_classes {test_loader.dataset.get_max_label()}"
        
        # All the declares needed for the training
        ## Declare loaders
        #self.train_loader = train_loader
        self.train_loader = iter(train_loader)
        self.valid_loader = valid_loader
        self.test_loader = test_loader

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
        # Pass model to device
        if in_media_train:
            self.model = model
            model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            self.model.load_state_dict(model_checkpoint)
            self.model = self.model.to(device)
        else:
            self.model = model.to(device)

        ## Declare optimizer
        self.lr = lr
        if (optimizer == 'SGD'): 
            # 5e-4
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-3)                  # for SGD
        elif (optimizer == 'Adam'): 
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=5e-4)                                    # for Adam
        else:
            print("Wrong optimizer")

        ## Declare LR scheduler
        self.lr_scheduler = lr_scheduler
        if lr_scheduler == "ReduceLROnPlateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=self.optimizer, mode='min', factor=0.1, patience=4)
        elif lr_scheduler == "StepLR":
            self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer=self.optimizer, step_size=1000, gamma=0.1)  
        elif lr_scheduler == "MultiStepLR":
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=self.optimizer, milestones=[10000,30000,70000], gamma=0.1) 
        else:
            print("No Scheduler declared")

        # ## Declare model_state name
        # self.total_model_state = "/models/" + model_state + ".pth"   
        
        # ## Declare csv file names
        # ### Train
        # self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        # train_header = ['Iteration', 'Loss']
        # with open(self.train_file_path, 'w', newline='') as csv_train:
        #     train_writer = csv.writer(csv_train)
        #     train_writer.writerow(train_header) 
        
        # ### Validation
        # self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        # val_header = ['Iteration', 'Loss', 'Metric']
        # with open(self.val_file_path, 'w', newline='') as csv_val:
        #     val_writer = csv.writer(csv_val)
        #     val_writer.writerow(val_header)
        
        # ### Evaluation
        # self.eval_file_path = "/training_stats/" + csv_results_filename + '_evaluation.csv'
        # eval_header = ['Model', 'Task', 'Iteration', 'Metric']
        # with open(self.eval_file_path, 'w', newline='') as csv_eval:
        #     eval_writer = csv.writer(csv_eval)
        #     eval_writer.writerow(eval_header)
        
        self.total_model_state = "/models/" + model_state + ".pth"   
        print("The model will be saved in ", self.total_model_state)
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
            
            self.eval_file_path = "/training_stats/" + csv_results_filename + '_evaluation.csv'
            eval_header = ['Model', 'Task', 'Iteration', 'Metric']
            with open(self.eval_file_path, 'w', newline='') as csv_eval:
                eval_writer = csv.writer(csv_eval)
                eval_writer.writerow(eval_header)
        
        else:
            self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
            self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
            self.eval_file_path = "/training_stats/" + csv_results_filename + '_evaluation.csv'
            
            # self.class_acc_file_path = []
            # for task in range(self.num_tasks):
            #     self.class_acc_file_path.append("/dumps/per_class_accs/" + csv_results_filename + '_per_class_accuracy_task_' + str(task) + '.csv')
            #     class_acc_header = ['Batch', 'Sample', 'Predictions', 'Labels']
            #     with open(self.class_acc_file_path[task], 'w', newline='') as csv_class_acc:
            #         class_acc_writer = csv.writer(csv_class_acc)
            #         class_acc_writer.writerow(class_acc_header)

        ## Declare lists to track the losses
        self.train_losses, self.val_losses, self.val_metrics = [], [], []

        # validation counter 
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0
        
    def trainstep(self, iteration):
        self.model.train()
        # if "pretrained" in self.pretrained_or_simple:
        #     self.model.model.train()

        if "pretrained" in self.pretrained_or_simple and "r3d18" in self.pretrained_or_simple:
            self.model.model.train()

        batch = next(self.train_loader)
        
        inputs, labels = batch     
        inputs = inputs.to(self.device)
        labels = labels.to(self.device)
        
        self.optimizer.zero_grad()
        
        predictions = self.model.forward(inputs)
        train_loss = self.criterion(predictions, labels)
        
        train_loss.backward()
        self.optimizer.step()

        self.train_losses.append(train_loss.item())

        # show predictions
        _, actual_predictions = torch.max(predictions.data, 1)
        print(f"Train Iteration {iteration} - Predictions {actual_predictions} - Labels {labels}")
    
        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = iteration-self.checkpoint
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.train_losses[check_start:check_end])/check_num
            print(100*'-')
            print (f'Iteration {iteration}, Loss: {checkpoint_loss:.4f}')
            print(100*'-')
            train_results_row = [iteration, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
        
        if self.lr_scheduler == "StepLR" or self.lr_scheduler == "MultiStepLR":
            self.scheduler.step()
        
        return None

    def validation(self, iteration):
        self.model.eval()
        # if "pretrained" in self.pretrained_or_simple:
        #     self.model.model.eval()

        if "pretrained" in self.pretrained_or_simple and "r3d18" in self.pretrained_or_simple:
            self.model.model.eval()

        # val_batch_losses, val_accuracies = [], []
        val_batch_losses = []
        total_predictions, correct = 0, 0 
        with torch.no_grad():
            for idx, batch in enumerate(self.valid_loader):
                inputs, labels = batch
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                model_outputs = self.model.forward(inputs)
                val_loss = self.criterion(model_outputs, labels)
                val_batch_losses.append(val_loss.item())

                _, predictions = torch.max(model_outputs.data, 1)
                   
                total_predictions += labels.size(0)
                correct += (predictions == labels).sum().item()
                print(f"Validation Iteration {idx} - Val loss {val_loss.item()} - Predictions {predictions} - Labels {labels}")
        val_loss = np.mean(val_batch_losses)
        accuracy = correct/total_predictions
        #val_accuracies.append(accuracy)
        print(f"Validation Iteration {iteration} - Accuracy {accuracy*100:.2f} % ")
        
        self.val_losses.append(val_loss)
        val_results_row = [iteration+1, val_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        self.val_losses.append(val_loss)
        self.val_metrics.append(accuracy)

        if self.lr_scheduler == "ReduceLROnPlateau":
            self.scheduler.step(val_loss)
        
        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        if self.val_metrics[self.val_counter] > self.max_val_acc:
            print(100*"-")
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
            print(100*"-")
            self.max_val_acc = self.val_metrics[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1

        return None

    def evaluation(self):
        self.model.eval()
        # if "pretrained" in self.pretrained_or_simple:
        #     self.model.model.eval()

        if "pretrained" in self.pretrained_or_simple and "r3d18" in self.pretrained_or_simple:
            self.model.model.eval()
         
        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0
        with torch.no_grad():
            for idx, batch in enumerate(tqdm(self.test_loader)):
                inputs, labels = batch
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                model_outputs = self.model.forward(inputs)
                _, predictions = torch.max(model_outputs.data, 1)
                total_predictions += labels.size(0)
                correct += (predictions == labels).sum().item()
                all_predictions.append(predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
        accuracy = correct/total_predictions
        print("Models accuracy {:.2f} % ".format(accuracy*100))

        metric_value = np.round(accuracy*100, 2)
        eval_results_row = [self.model_name, self.task_type, metric_value]
        with open(self.eval_file_path, 'a', newline='') as csv_eval:
            eval_writer = csv.writer(csv_eval)
            eval_writer.writerow(eval_results_row)

        if "DONT SAVE" not in self.total_model_state:
            torch.save(self.model.state_dict(), self.total_model_state)

        # for i in range(len(all_predictions)):
        #     print(f"all_predictions[{i}]: {all_predictions[i]}")
        #     print(f"all_labels[{i}]: {all_labels[i]}")
        #     print(100*"-")
        #     for j in range(len(all_predictions[i])):
        #         eval_results_row = ["Predictions - Labels", f"Batch {i} Sample {j}", all_predictions[i][j], all_labels[i][j]]
        #         with open(self.eval_file_path, 'a', newline='') as csv_eval:
        #             eval_writer = csv.writer(csv_eval)
        #             eval_writer.writerow(eval_results_row)
        return None

#################################################################################################################################################
###                                                     model_train_val_loop                                                                  ###
#################################################################################################################################################

def model_train_val_loop(
        model, 
        train_loader, 
        val_loader, 
        optimizer, 
        criterion,
        lr, 
        lr_scheduler,
        model_state, 
        csv_results_filename,
        epochs, 
        checkpoint, 
        early_stopping_cut, 
        pretrained_or_simple,
        device
    ):
    assert (model.num_classes -1) == train_loader.dataset.get_max_label(), f"ERROR 505 : Model num_classes {model.num_classes} must match train_loader num_classes {train_loader.dataset.get_max_label()}"
    assert (model.num_classes -1) == val_loader.dataset.get_max_label(), f"ERROR 505 : Model num_classes {model.num_classes} must match val_loader num_classes {train_loader.dataset.get_max_label()}"
       
    model = model.to(device)

    optimizer = optimizer(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4) # for SGD
    #optimizer = optimizer(model.parameters(), lr=lr, weight_decay=5e-4) # for Adam
    
    if lr_scheduler == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, mode='min', factor=0.1, patience=4)
    

    total_model_state = "/models/" + model_state + ".pth"   
        
    train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
    train_header = ['Iteration', 'Epoch', 'Loss']
    with open(train_file_path, 'w', newline='') as csv_train:
        train_writer = csv.writer(csv_train)
        train_writer.writerow(train_header) 
    
    val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
    val_header = ['Iteration', 'Epoch', 'Loss', 'Metric']
    with open(val_file_path, 'w', newline='') as csv_val:
        val_writer = csv.writer(csv_val)
        val_writer.writerow(val_header)

    val_metric  = 0.0   
    total_train_steps = len(train_loader)
    total_val_steps = len(val_loader)
    train_losses, val_losses = [], []
    train_batch_losses, val_batch_losses = [], [] 
    min_val_loss, model_state_update = np.inf, 0
    early_stopping_counter = 0 # to count how many epochs without improvement
    #early_stopping_cut = 125 # how many epochs without improvement to wait before stopping
    for epoch in range(epochs):
        model.train()
        if "pretrained" in pretrained_or_simple:
            model.model.train()
        #loss_per_batch = 0.0
        train_batch_losses_helper = []
        print("*"*100)
        print("*****"," "*31,"Train Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*31,"*****")
        print("*"*100)
        # logger.info("Train Loop Epoch [{}/{}]".format(epoch+1, epochs))
        for idx, batch in enumerate(train_loader):
            # inputs = Num_batch*features
            inputs, labels = batch
            
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # print(f"idx {idx} inputs shape: {inputs.shape}")
            # print(f"idx {idx} labels shape: {labels.shape}, type: {type(labels)}, are: {labels}")

            # zero the parameter gradients
            optimizer.zero_grad()
            # forward -> predictions
            predictions = model.forward(inputs)
            # print(f"idx {idx} predictions shape: {predictions.shape}, type: {type(predictions)}")
            
            # print(f"idx {idx} predictions type: {type(predictions)}")
            # print(f"idx {idx} predictions shape: {predictions.shape}")
            # print(f"idx {idx} for 0 : pred : {predictions[0]}, label : {labels[0]}")
                  
            # MSE(predictions,true_labels)
            train_loss = criterion(predictions, labels)
            train_batch_losses_helper.append(train_loss.item())
            # print(f"idx {idx} train_loss type: {type(train_loss)}")
            
            #loss_per_batch += loss.item()
            if idx % checkpoint == 0 and idx != 0:
                checkpoint_loss = sum(train_batch_losses_helper[idx-checkpoint:idx])/checkpoint
                print ('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'.format(epoch+1, epochs, idx+1, total_train_steps, checkpoint_loss))
                # logger.info('Step [{}/{}], Loss: {:.4f}'.format(idx+1, total_train_steps, checkpoint_loss))
                train_results_row = [idx+1, epoch+1, checkpoint_loss]
                with open(train_file_path, 'a', newline='') as csv_train:
                    train_writer = csv.writer(csv_train)
                    train_writer.writerow(train_results_row)

            # calculate the parameters gradient  
            train_loss.backward()
            # print(f"idx {idx} train_loss backward : {train_loss}")
            # parameter update
            optimizer.step()
            
        train_batch_losses.append(train_batch_losses_helper)
        train_losses.append(np.mean(train_batch_losses[epoch]))

        val_batch_losses_helper, val_accuracies = [], []
        total_predictions, correct = 0, 0        
        print("*"*100)
        print("*****"," "*28,"Validation Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*29,"*****")
        print("*"*100)
        #logger.info("Validation Loop Epoch [{}/{}]".format(epoch+1, epochs))
        model.eval()
        if "pretrained" in pretrained_or_simple:
            model.model.eval()
        with torch.no_grad():
            for idx, batch in enumerate(val_loader):
                # inputs = Num_batch*features
                inputs, labels = batch
                 
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                # forward -> predictions
                model_outputs = model.forward(inputs)
                # MSE(predictions,true_labels)
                val_loss = criterion(model_outputs, labels)
                val_batch_losses_helper.append(val_loss.item())

                #loss_per_batch += loss.item()
                if idx % checkpoint == 0 and idx != 0:
                    checkpoint_loss = sum(val_batch_losses_helper[idx-checkpoint:idx])/checkpoint
                    print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'.format(epoch+1, epochs, idx+1, total_val_steps, checkpoint_loss))
                    #logger.info('Step [{}/{}], Loss: {:.4f}'.format(idx+1, total_val_steps, checkpoint_loss))
                    val_results_row = [idx+1, epoch+1, checkpoint_loss, val_metric]
                    with open(val_file_path, 'a', newline='') as csv_val:
                        val_writer = csv.writer(csv_val)
                        val_writer.writerow(val_results_row)
                
                # get the validation predictions
                _, predictions = torch.max(model_outputs.data, 1)
                   
                total_predictions += labels.size(0)
                correct += (predictions == labels).sum().item()
        accuracy = correct/total_predictions
        val_accuracies.append(accuracy)
        print("Validation Epoch [{}/{}] - Accuracy {:.2f} % ".format(epoch+1, epochs, accuracy*100))
        #logger.info("Validation Epoch [{}/{}] - Accuracy {:.4f}".format(epoch+1, epochs, accuracy))

        val_batch_losses.append(val_batch_losses_helper)
        val_losses.append(np.mean(val_batch_losses[epoch]))
        
        val_metric = correct/total_predictions
        val_results_row = [23.03, epoch+1, val_losses[epoch], val_metric]
        with open(val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
            
        if val_losses[epoch] < min_val_loss:
            print(f'Validation Loss Decreased from {min_val_loss:.6f} to {val_losses[epoch]:.6f}, Saving The Model...')
            min_val_loss = val_losses[epoch]
            model_state_update+=1
            if model_state!="DONT SAVE":
                # Saving State Dict total_model_state
                #torch.save(model_trained.state_dict(), "/home/kspathis/models/"+model_state+".pth")
                torch.save(model.state_dict(), total_model_state)
            early_stopping_counter = 0 # reset counter when there's improvement
        else:
            early_stopping_counter += 1 # increment counter if no improvement
            if early_stopping_counter >= early_stopping_cut:
                print("$"*100)
                print("$$$$$"," "*28,"Early stopping at epoch",epoch+1," "*29,"$$$$$")
                print("$"*100)
                #logger.info("Early stopping at epoch"+str(epoch+1))
                break
        
        if lr_scheduler == "ReduceLROnPlateau":
            scheduler.step(val_losses[epoch])
        
    print("The model updated its state a total of "+str(model_state_update)+" times!")
    return model, train_losses, val_losses, val_accuracies

#################################################################################################################################################
###                                                   standard_model_training                                                                 ###
#################################################################################################################################################

def standard_model_training(
        model: torch.nn.Module, 
        train_loader: DataLoader, 
        optimizer: torch.optim.Optimizer, 
        criterion: torch.nn.Module,
        lr: float, 
        model_state: str, 
        csv_results_filename: str,
        epochs: int, 
        checkpoint: int, 
        pretrained_or_simple: str,
        device: torch.device
    ) -> Tuple[torch.nn.Module, List[float]]:
    """ Standard training loop for a model

    Args:
        model (torch.nn.Module): a pytorch model
        train_loader (torch.utils.data.DataLoader): the trainset loader
        optimizer (torch.optim.Optimizer): _description_
        criterion (torch.nn.Module): _description_
        lr (float): _description_
        model_state (str): _description_
        csv_results_filename (str): _description_
        epochs (int): _description_
        checkpoint (int): _description_
        pretrained_or_simple (str): _description_
        device (torch.device): _description_

    Returns:
        Tuple[torch.nn.Module, List[float]]: _description_
    """
    model = model.to(device)
    optimizer = optimizer(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    
    total_model_state = "/models/" + model_state + ".pth"   
        
    train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
    train_header = ['Iteration', 'Epoch', 'Loss']
    with open(train_file_path, 'w', newline='') as csv_train:
        train_writer = csv.writer(csv_train)
        train_writer.writerow(train_header) 
    
    total_train_steps = len(train_loader)
    train_losses = []
    train_batch_losses = [] 
    for epoch in range(epochs):
        model.train()
        if "pretrained" in pretrained_or_simple:
            model.model.train()
        #loss_per_batch = 0.0
        train_batch_losses_helper = []
        print("*"*100)
        print("*****"," "*31,"Train Loop Epoch [{}/{}]".format(epoch+1, epochs)," "*31,"*****")
        print("*"*100)
        for idx, batch in enumerate(train_loader):
            inputs, labels = batch
            inputs = inputs.to(device)
            labels = labels.to(device)
            # zero the parameter gradients
            optimizer.zero_grad()
            # forward -> predictions
            predictions = model.forward(inputs)
            # MSE(predictions,true_labels)
            train_loss = criterion(predictions, labels)
            train_batch_losses_helper.append(train_loss.item())
            #loss_per_batch += loss.item()
            if idx % checkpoint == 0 and idx != 0:
                checkpoint_loss = sum(train_batch_losses_helper[idx-checkpoint:idx])/checkpoint
                print ('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'.format(epoch+1, epochs, idx+1, total_train_steps, checkpoint_loss))
                # logger.info('Step [{}/{}], Loss: {:.4f}'.format(idx+1, total_train_steps, checkpoint_loss))
                train_results_row = [idx+1, epoch+1, checkpoint_loss]
                with open(train_file_path, 'a', newline='') as csv_train:
                    train_writer = csv.writer(csv_train)
                    train_writer.writerow(train_results_row)
            # calculate the parameters gradient  
            train_loss.backward()
            # parameter update
            optimizer.step()
            
        train_batch_losses.append(train_batch_losses_helper)
        train_losses.append(np.mean(train_batch_losses[epoch]))

        torch.save(model.state_dict(), total_model_state)
        
    return model, train_losses

#################################################################################################################################################
###                                                   standard_model_evaluation                                                               ###
#################################################################################################################################################

def standard_model_evaluation(
        trained_model, 
        test_loader, 
        model_name,
        task_type,
        csv_results_filename,
        device,
        # class_names, 
        # confusion_matrix_image_path=None
    ):
    eval_file_path = "/training_stats/" + csv_results_filename + '_evaluation.csv'
    eval_header = ['Model', 'Task', 'Metric']
    with open(eval_file_path, 'w', newline='') as csv_eval:
        eval_writer = csv.writer(csv_eval)
        eval_writer.writerow(eval_header)
    
    all_predictions, all_labels = [], []
    total_predictions, correct = 0, 0
    with torch.no_grad():
        for idx, batch in enumerate(tqdm(test_loader)):
            # inputs = Num_batch*features
            inputs, labels = batch
            #inputs, labels = Variable(inputs), Variable(labels)
            inputs = inputs.to(device)
            labels = labels.to(device)

            # forward -> predictions
            model_outputs = trained_model.forward(inputs)
            _, predictions = torch.max(model_outputs.data, 1)
                   
            total_predictions += labels.size(0)
            correct += (predictions == labels).sum().item()
            all_predictions.append(predictions.cpu().numpy().tolist())
            all_labels.append(labels.cpu().numpy().tolist())
    accuracy = correct/total_predictions
    print("Models accuracy {:.2f} % ".format(accuracy*100))

    metric_value = np.round(accuracy*100, 2)
    eval_results_row = [model_name, task_type, metric_value]
    with open(eval_file_path, 'a', newline='') as csv_eval:
        eval_writer = csv.writer(csv_eval)
        eval_writer.writerow(eval_results_row)

    for i in range(len(all_predictions)):
        print(f"all_predictions[{i}]: {all_predictions[i]}")
        print(f"all_labels[{i}]: {all_labels[i]}")
        print(100*"-")
        for j in range(len(all_predictions[i])):
            eval_results_row = [f"Predictions-Labels batch {i} sample {j}", all_predictions[i][j], all_labels[i][j]]
            with open(eval_file_path, 'a', newline='') as csv_eval:
                eval_writer = csv.writer(csv_eval)
                eval_writer.writerow(eval_results_row)
    
    # # Flatten the nested lists to create 1D arrays
    # flat_predictions = np.concatenate(all_predictions)
    # flat_labels = np.concatenate(all_labels)

    # # Create a confusion matrix
    # confusion_mat = confusion_matrix(flat_labels, flat_predictions)

    # # Save the confusion matrix as an image
    # if confusion_matrix_image_path:
    #     save_confusion_matrix(confusion_mat, class_names, confusion_matrix_image_path)

    return accuracy

#################################################################################################################################################
###                                                      TrainTestLoop                                                                        ###
#################################################################################################################################################


class TrainTestLoop:
    def __init__(
            self, 
            model, 
            train_loader, 
            test_loader, 
            criterion,
            optimizer,
            lr, 
            model_state, 
            csv_results_filename, 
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
        self.model = model.to(device)
        self.max_iteration = len(train_loader)
        self.train_loader = iter(train_loader)
        self.test_loader = test_loader

        self.criterion = criterion
        self.optimizer = optimizer(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
        
        self.device = device 
        
        self.min_eval_loss = np.inf
        self.total_model_state = "/models/" + model_state + ".pth"   
        
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.test_file_path = "/training_stats/" + csv_results_filename + '_test.csv'
        test_header = ['Iteration', 'Loss', 'Accuracy']
        with open(self.test_file_path, 'w', newline='') as csv_test:
            test_writer = csv.writer(csv_test)
            test_writer.writerow(test_header)
    
    def get_max_iteration(self):
        return self.max_iteration
    
    def train_step(self, iteration):        
        self.model.train()
        batch = next(self.train_loader)
        inputs, labels = batch
        
        inputs = inputs.to(self.device)
        labels = labels.to(self.device)
        
        self.optimizer.zero_grad()
        predictions = self.model.forward(inputs)
        train_loss = self.criterion(predictions, labels)
         
        train_results_row = [iteration+1, train_loss.item()]
        with open(self.train_file_path, 'a', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_results_row)

        if train_loss < self.min_eval_loss:
            self.min_eval_loss = train_loss
            torch.save(self.model.state_dict(), self.total_model_state)
        
        train_loss.backward()
        self.optimizer.step()

        return {'train loss': train_loss.item()}
    
    def validation_step(self, iteration):
        self.model.eval()
        val_batch_losses = []
        total_predictions, correct = 0, 0 
        with torch.no_grad():
            for idx, batch in enumerate(self.test_loader):
                inputs, labels = batch
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                model_outputs = self.model.forward(inputs)
                val_loss = self.criterion(model_outputs, labels)
                val_batch_losses.append(val_loss.item())

                _, predictions = torch.max(model_outputs.data, 1)
                   
                total_predictions += labels.size(0)
                correct += (predictions == labels).sum().item()
        val_loss = np.mean(val_batch_losses)
        accuracy = correct/total_predictions
        
        test_results_row = [iteration+1, val_loss, accuracy]
        with open(self.test_file_path, 'a', newline='') as csv_test:
            test_writer = csv.writer(csv_test)
            test_writer.writerow(test_results_row)
        
        """
        if val_loss < self.min_eval_loss:
            self.min_eval_loss = val_loss
            torch.save(self.model.state_dict(), self.total_model_state)
        """
        return {'val_loss': val_loss, 'accuracy': accuracy} 