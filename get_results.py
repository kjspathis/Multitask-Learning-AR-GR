import csv
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import torch
from tqdm import tqdm

from utils.utils import extract_predictions_and_labels, save_confusion_matrix


class GetResultFromTrainedModel:
    def __init__(
            self, 
            train_or_results,
            model, 
            testloader,  
            loss_fn, 
            num_tasks,
            model_state, 
            csv_results_filename, 
            device,
            pretrained_model_path
        ) -> None:
        
        if "hps" in train_or_results:
            self.mtl_testloader = testloader
        elif "sps" in train_or_results:
            self.mtl_testloader = testloader
        elif "lws" in train_or_results:
            self.mtl_testloader = testloader
        elif "matl" in train_or_results:
            self.mtl_testloader = testloader
        else:
            print("Wrong input for the train_or_results!")

        self.testloader = testloader
        
        # Initialize loss and metric functions
        self.loss_fn = loss_fn
         
        # Define device
        self.num_tasks = num_tasks
        self.device = device
          
        # Define lists to track evaluation
        self.predictions_per_tasks = [[] for _ in range(0,self.num_tasks)]
        self.labels_per_tasks = [[] for _ in range(0,self.num_tasks)]

        # Pass model to device
        self.model = model
        model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
        self.model.load_state_dict(model_checkpoint)
        self.model = self.model.to(device)

        self.total_model_state = "/models/" + model_state + ".pth"   

        self.csv_results_filename = csv_results_filename
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'

        self.class_acc_file_path = []
        for task in range(self.num_tasks):
            self.class_acc_file_path.append("/dumps/per_class_accs/" + csv_results_filename + '_per_class_accuracy_task_' + str(task) + '.csv')
            class_acc_header = ['Batch', 'Sample', 'Predictions', 'Labels']
            with open(self.class_acc_file_path[task], 'w', newline='') as csv_class_acc:
                class_acc_writer = csv.writer(csv_class_acc)
                class_acc_writer.writerow(class_acc_header)
   
    def get_results_mtl(self, write_or_not=False):
        self.model.eval()

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        
        self.predictions_per_tasks = [[] for _ in range(0,self.num_tasks)]
        self.labels_per_tasks = [[] for _ in range(0,self.num_tasks)]
        
        with torch.no_grad():
            for idx, batch in enumerate(tqdm(self.mtl_testloader)):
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
                # print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        print(f"Test loss: {total_loss}, Accuracy: {accuracy} %")
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper) 
            print(f"Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")    
        
        if write_or_not:
            val_results_row = ["inference", "ALL", total_loss, accuracy]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            
            for task in range(0,self.num_tasks):
                val_results_row = ["inference", task, loss_per_task[task], accuracy_per_task[task]]
                with open(self.val_file_path, 'a', newline='') as csv_val:
                    val_writer = csv.writer(csv_val)
                    val_writer.writerow(val_results_row)

        return None
    
    def get_per_class_acc(self):
        for task in range(self.num_tasks):
            for batch_i in range(len(self.predictions_per_tasks[task])):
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
            conf_matrix_file_path = "/dumps/confusion_matrix/" + self.csv_results_filename + '_confusion_matrix_' + str(task) + '.png'
            save_confusion_matrix(results_matrix, class_names_per_tasks[task], conf_matrix_file_path)
            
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