import torch
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
import random
import numpy as np
from sklearn import feature_selection
import pickle as pkl
from os import path as osp

SYS_TEXT = "You are a breast specialist."


def read_data(data_add):
    return pd.read_csv(data_add)


# Multiple Class Task with Text Generation Task Dataset
class MWRDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=256, truncate=True, filtered=False, merged=False):
        self.df = data
        self.df = self.df.dropna()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.feature_cols = []
        self.feature_cols.extend(
            [
                col
                for col in self.df.columns
                if "Unnamed" not in col
                and "Examination ID" not in col
                and "Conclusion" not in col
                and "r:Th" not in col
                and "y_binary" not in col
            ]
        )
        self.truncate = truncate
        self.filtered = filtered
        self.merged = merged
        self.min = torch.tensor(self.df[self.feature_cols].min().values.tolist(), dtype=torch.float).min().item()
        self.max = torch.tensor(self.df[self.feature_cols].max().values.tolist(), dtype=torch.float).max().item()
        self.temp_unique = int((self.max - self.min) * 10)
        self.features = self.df[self.feature_cols].to_numpy()
        self.features = ((self.features - self.min) * 10).astype(np.int32)
        self.temp_unique = self.features.max().item() + 1
        all_label = torch.tensor(self.df["r:Th"].values.tolist(), dtype=torch.long).numpy()
        all_features = torch.tensor(self.df[self.feature_cols].values.tolist(), dtype=torch.float).numpy()
        indices = {}
        if not osp.exists("indices.pkl"):
            corrcoef = []
            for i in range(all_features.shape[1]):
                try:
                    corr = feature_selection.chi2(all_features[:, i][:, None], all_label[:, None])[0]
                except:
                    continue
                corrcoef.append(corr)
            corrcoef = torch.tensor(corrcoef).squeeze(1)
            top_index = torch.topk(corrcoef, k=20).indices
            indices["first_indices"] = top_index.numpy()
        else:
            top_index = torch.tensor(pkl.load(open("indices.pkl", "rb"))["first_indices"], dtype=torch.int64)
        all_features = all_features[:, top_index]

        data_aug = np.power(all_features, 2)
        for i in range(all_features.shape[1]):
            for j in range(i + 1, all_features.shape[1]):
                data_aug = np.concatenate((data_aug, np.multiply(all_features[:, i], all_features[:, j])[:, None]), axis=1)
        all_features = torch.tensor(np.concatenate([all_features, data_aug], axis=1), dtype=torch.float32)

        if not osp.exists("indices.pkl"):
            corrcoef = []
            for i in range(all_features.shape[1]):
                try:
                    corr = feature_selection.chi2(all_features[:, i][:, None], all_label[:, None])[0]
                except:
                    continue
                corrcoef.append(corr)
            corrcoef = torch.tensor(corrcoef).squeeze(1)
            top_index = torch.where(corrcoef > 1000)[0]
            indices["second_indices"] = top_index.numpy()
            with open("indices.pkl", "wb") as f:
                pkl.dump(indices, f)
        else:
            top_index = torch.tensor(pkl.load(open("indices.pkl", "rb"))["second_indices"], dtype=torch.int64)
        all_features = all_features[:, top_index]

        all_features = (all_features - all_features.min(dim=0).values) / (
            all_features.max(dim=0).values - all_features.min(dim=0).values
        )
        self.features = all_features

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        features = self.features[idx]  # ( - self.min) / (self.max - self.min)
        # label = torch.tensor(row['r:Th'], dtype=torch.long)
        label = torch.tensor(row["r:Th"], dtype=torch.long)

        # CREATE INPUT FROM TEMPERATURE READINGS
        input_text = self.create_temperature_input(row)

        # TARGET IS THE SYNTHETIC CONCLUSION
        if self.filtered:
            target_text = row["Conclusion Filterd"]
            target_text = target_text.lstrip()
            if ".2." in target_text or ". 2.":
                target_text = target_text.replace("2.", "")
        else:
            target_text = row["Conclusion (Tr)"]

        if self.truncate:
            input_tokenized = self.tokenizer(
                input_text, padding="max_length", truncation=True, max_length=self.max_length, return_tensors="pt"
            )
            target_tokenized = self.tokenizer(
                target_text, padding="max_length", truncation=True, max_length=64, return_tensors="pt"
            )
            return (
                features[:, None],
                label,
                input_tokenized["input_ids"].squeeze(0),
                input_tokenized["attention_mask"].squeeze(0),
                target_tokenized["input_ids"].squeeze(0),
                torch.ones_like(target_tokenized["input_ids"].squeeze(0)),
            )

        else:
            input_tokenized = self.tokenizer(input_text, return_tensors="pt")
            target_tokenized = self.tokenizer(target_text, return_tensors="pt")

            inp_token_mask = torch.zeros_like(input_tokenized["input_ids"].squeeze(0))
            if self.merged:
                inp_token_mask[input_tokenized["input_ids"].squeeze(0) == 0] = 1

            return (
                features,
                label,
                input_tokenized["input_ids"].squeeze(0),
                target_tokenized["input_ids"].squeeze(0),
                inp_token_mask,
            )

    def create_temperature_input(self, row):
        """
        Convert temperature readings into a text prompt for T5 using your exact column format
        """
        # Column names in order
        temp_columns = [
            "R1 int",
            "L1 int",
            "R2 int",
            "L2 int",
            "R3 int",
            "L3 int",
            "R4 int",
            "L4 int",
            "R5 int",
            "L5 int",
            "R6 int",
            "L6 int",
            "R7 int",
            "L7 int",
            "R8 int",
            "L8 int",
            "R9 int",
            "L9 int",
            "T1 int",
            "T2 int",
            "R0 int",
            "L0 int",
            "R1 sk",
            "L1 sk",
            "R2 sk",
            "L2 sk",
            "R3 sk",
            "L3 sk",
            "R4 sk",
            "L4 sk",
            "R5 sk",
            "L5 sk",
            "R6 sk",
            "L6 sk",
            "R7 sk",
            "L7 sk",
            "R8 sk",
            "L8 sk",
            "R9 sk",
            "L9 sk",
            "T1 sk",
            "T2 sk",
            "R0 sk",
            "L0 sk",
        ]
        first_place_dic = {
            "2": "twenty",
            "3": "thirty",
            "4": "forty",
        }
        second_place_dic = {
            "0": "zero",
            "1": "one",
            "2": "two",
            "3": "three",
            "4": "four",
            "5": "five",
            "6": "six",
            "7": "seven",
            "8": "eight",
            "9": "nine",
        }
        third_place_dic = {
            "0": "zero",
            "1": "one",
            "2": "two",
            "3": "three",
            "4": "four",
            "5": "five",
            "6": "six",
            "7": "seven",
            "8": "eight",
            "9": "nine",
        }

        temp_columns = random.sample(temp_columns, k=len(temp_columns))
        # Create the temperature reading string
        temp_readings = []
        for col in temp_columns:
            value = row[col]
            str_value = ""
            for idx, character in enumerate(str(value)[:4]):
                if idx == 0:
                    str_value += first_place_dic[character] + " "
                elif idx == 1:
                    str_value += second_place_dic[character] + " "
                elif idx == 2:
                    str_value += "point" + " "
                else:
                    str_value += third_place_dic[character] + " degrees Celsius"

            # Clean up column name for display (remove spaces, make consistent)
            clean_name = col
            if "int" in clean_name:
                clean_name = clean_name.replace("int", "interior")
            elif "sk" in clean_name:
                clean_name = clean_name.replace("sk", "skin")
            if self.merged:
                temp_readings.append(f"{clean_name} is <pad>")
            else:
                temp_readings.append(f"{clean_name}: {str_value}")

        # Create the full input prompt
        input_text = (
            "Temperature readings:\n"
            + ", ".join(temp_readings)
            + "Please provide a relevant diagnosis based on the above temperature data."
        )
        return input_text


def collate_fn(batch):
    features, label, inp_token, trg_token, inp_token_mask = zip(*batch)
    features = torch.stack(features, dim=0)
    label = torch.stack(label, dim=0)

    inp_padded = pad_sequence(inp_token, batch_first=True, padding_value=0)
    trg_padded = pad_sequence(trg_token, batch_first=True, padding_value=0)

    inp_masks = (inp_padded != 0).float()
    trg_masks = (trg_padded != 0).float()

    batch_token_mask = torch.zeros_like(inp_padded)
    for i in range(inp_padded.shape[0]):
        sing_token_mask = inp_token_mask[i]
        batch_token_mask[i, : sing_token_mask.shape[0]] = sing_token_mask

    return features, label, inp_padded, inp_masks, trg_padded, trg_masks, batch_token_mask


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-add", type=str, default="F:/T5_fintune_set/mwr_multcls_processed.csv")
    parser.add_argument("--model-path", type=str, default="F:/huddging_face_model/t5-large")
    parser.add_argument("--truncate", type=bool, default=False)
    args = parser.parse_args()

    data_add = args.data_add
    model_path = args.model_path
    truncate = args.truncate

    tokenizer = T5Tokenizer.from_pretrained(model_path, local_files_only=True)
    data = read_data(data_add)
    train_set = MWRDataset(data, tokenizer, truncate=truncate, filtered=True, merged=False)
    if truncate:
        train_loader = DataLoader(train_set, batch_size=1)
    else:
        train_loader = DataLoader(train_set, batch_size=32, collate_fn=collate_fn)
    for idx, (features, label, inp_token, inp_mask, trg_token, trg_mask, batch_token_mask) in enumerate(train_loader):
        if idx == 0:
            feat_shape = features.shape
            lab_shape = label.shape
            inp_shape = inp_token.shape
            inp_m_shape = inp_mask.shape
            trg_shape = trg_token.shape
            trg_m_shape = trg_mask.shape
        else:
            if (
                features.shape != feat_shape
                or label.shape != lab_shape
                or inp_token.shape != inp_shape
                or inp_mask.shape != inp_m_shape
                or trg_token.shape != trg_shape
                or trg_mask.shape != trg_m_shape
            ):
                import pdb

                pdb.set_trace()
        pass
