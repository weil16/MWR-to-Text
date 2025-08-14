# Data Process
## 1.llama_infer.py
### Filter some noise in origin conlusion, eg. hardning size which cannot be concluded by breast temperature. Input: origin mwr data, Output: mwr data with filtered conclusion
#### Usage: python llama_infer.py --model-path your_llama_model_path --data-add your_origin_data_add --save-add your_new_add_for_save_filtered_data

## 2.process_data.py
### To enhance the diversity of the model's output and improve its ability to summarize based on different r:Th scales, add distinct prefixes to the conclusions corresponding to each scale. Input: filtered_data_add, Output: new address for save processed data

## 3.reg_process.py
### To increase the diversity of input features, apply nonlinear operations on the original input data for feature augmentation. Input: processed_data_add.
#### Usage: python reg_process.py --data-add your_processed_data_add. This script will generate new data represent your old data.

## 4.preprocess_temp.py
### Normalize the original temperature features based on T1 and T2 values from each individual’s data. Input: reg processed data add; Output: new add for added normalization data.

## 5.oversample.py
### Address the large-scale imbalance across different scales and binary classes in the data through oversampling. Input: normalized data add. Output: oversampled data add

# Train
## v1main.py
### Main training script for multi-class classification models and T5 fine-tuning. You can modify the hyperparameters in args of v1 main.py according to your own environment.
#### Usage: python v1main.py --model-path your_t5_model_path --data-add your_oversampled_data_add --evaluate-model your_bert_model

## v1_binary_main.py
### Binary classification model training script.
#### Usage: python v1_binary_main.py --data-add your_oversampled_binary_data_add

# Infer
## infer_main.py
### Inference script for binary and multi-class classification models as well as T5 fine-tuned models.
#### Usage: python infer_main.py --data-add your_data_add --model-path your_t5_model_path --binary_resume your_binary_model_checkpoint --resume your_diagnose_model_checkpoint