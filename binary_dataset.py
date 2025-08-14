import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from sklearn import feature_selection
import pickle as pkl
from os import path as osp

SYS_TEXT = "You are a breast specialist."


def read_data(data_add):
    return pd.read_csv(data_add)


# Binary Task Dataset
class BinaryDataset(Dataset):
    def __init__(self, data):
        self.df = data
        self.df = self.df.dropna()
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
        self.min = torch.tensor(self.df[self.feature_cols].min().values.tolist(), dtype=torch.float).min().item()
        self.max = torch.tensor(self.df[self.feature_cols].max().values.tolist(), dtype=torch.float).max().item()
        self.temp_unique = int((self.max - self.min) * 10)
        self.features = self.df[self.feature_cols].to_numpy()
        self.features = ((self.features - self.min) * 10).astype(np.int32)
        self.temp_unique = self.features.max().item() + 1
        all_label = torch.tensor(self.df["y_binary"].values.tolist(), dtype=torch.long).numpy()
        all_features = torch.tensor(self.df[self.feature_cols].values.tolist(), dtype=torch.float).numpy()
        indices = {}
        if not osp.exists("binary_indices.pkl"):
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
            top_index = torch.tensor(pkl.load(open("binary_indices.pkl", "rb"))["first_indices"], dtype=torch.int64)
        all_features = all_features[:, top_index]

        data_aug = np.power(all_features, 2)
        for i in range(all_features.shape[1]):
            for j in range(i + 1, all_features.shape[1]):
                data_aug = np.concatenate((data_aug, np.multiply(all_features[:, i], all_features[:, j])[:, None]), axis=1)
        all_features = torch.tensor(np.concatenate([all_features, data_aug], axis=1), dtype=torch.float32)

        if not osp.exists("binary_indices.pkl"):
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
            with open("binary_indices.pkl", "wb") as f:
                pkl.dump(indices, f)
        else:
            top_index = torch.tensor(pkl.load(open("binary_indices.pkl", "rb"))["second_indices"], dtype=torch.int64)
        all_features = all_features[:, top_index]
        self.input_dims = all_features.shape[1]
        all_features = (all_features - all_features.min(dim=0).values) / (
            all_features.max(dim=0).values - all_features.min(dim=0).values
        )
        self.features = all_features

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        features = self.features[idx]
        label = torch.tensor(row["y_binary"], dtype=torch.long)

        return features, label
