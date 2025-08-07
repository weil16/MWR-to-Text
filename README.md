# Data Process
## 1.llama_infer.py
### Filter some noise in origin conlusion, eg. hardning size which cannot be concluded by breast temperature.

## 2.process_data.py
### To enhance the diversity of the model's output and improve its ability to summarize based on different r:Th scales, add distinct prefixes to the conclusions corresponding to each scale.

## 3.feature_extraction_interal.py && feature_extraction_skin.py
### To increase the diversity of input features, apply nonlinear operations on the original input data for feature augmentation.

## 4.preprocess_temp.py
### Normalize the original temperature features based on T1 and T2 values from each individual’s data.

## 5.oversample.py
### Address the large-scale imbalance across different scales and binary classes in the data through oversampling.

# Train
## v1main.py
### Main training script for multi-class classification models and T5 fine-tuning.

## vi_binary_main.py
### Binary classification model training script.

# Infer
## infer_main.py
### Inference script for binary and multi-class classification models as well as T5 fine-tuned models.