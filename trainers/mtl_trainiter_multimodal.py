import csv
import numpy as np
import torch
from tqdm import tqdm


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

class TrainerMultimodalTVT:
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
            #self.model.model.train()
            self.model.model_rgb.train()
            self.model.model_depth.train()
        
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
            #self.model.model.eval()
            self.model.model_rgb.eval()
            self.model.model_depth.eval()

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
            #self.model.model.eval()
            self.model.model_rgb.eval()
            self.model.model_depth.eval()
        torch.save(self.model.state_dict(), self.total_model_state)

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

################################################################################################################################################################
###                                        Multitask Model Train Validation Loop with Cross Stich Sharing TVT                                        ### end ###
################################################################################################################################################################
