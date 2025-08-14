import pandas as pd
import numpy as np
from tqdm import tqdm
import pickle as pkl
from matplotlib import pyplot as plt

COLUMNS = [
    "R0 int",
    "L0 int",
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
    "R0 sk",
    "L0 sk",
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
]

FEAT_COLUMNS = [
    "r:Th",
    "skin_rms",
    "int_rms",
    "left_skin_std",
    "left_inte_std",
    "right_skin_std",
    "right_inte_std",
    "left_nipple_skin",
    "left_nipple_inte",
    "right_nipple_skin",
    "right_nipple_inte",
]

# Select thresholds based on the data distribution of each scale.
THRESHOLD_COLUMNS = {
    "skin_rms": 1.5,
    "int_rms": 1.4,
    "left_skin_std": 0.8,
    "left_inte_std": 0.6,
    "right_skin_std": 0.8,
    "right_inte_std": 0.58,
    "left_nipple_skin": 1.5,
    "left_nipple_inte": 1.2,
    "right_nipple_skin": 1.4,
    "right_nipple_inte": 1,
}


# Construct higher-order input features such as RMS, standard deviation (std), and nipple-related features.
def process_data(data, ls_col, li_col, rs_col, ri_col):
    data["skin_rms"] = ""
    data["int_rms"] = ""
    data["left_skin_std"] = ""
    data["left_inte_std"] = ""
    data["right_skin_std"] = ""
    data["right_inte_std"] = ""
    data["left_nipple_skin"] = ""
    data["left_nipple_inte"] = ""
    data["right_nipple_skin"] = ""
    data["right_nipple_inte"] = ""

    for index in tqdm(range(len(data))):
        sub_data = data.iloc[index].copy()

        # The root mean squared difference between the mirrored points from the left onto the right mammary gland
        rms = np.pow(np.sum(sub_data[ls_col[:-1]].to_numpy() - sub_data[rs_col[:-1]].to_numpy(), axis=0), 2) / 9
        rms = np.sqrt(rms)
        sub_data["skin_rms"] = rms
        rms = np.pow(np.sum(sub_data[li_col[:-1]].to_numpy() - sub_data[ri_col[:-1]].to_numpy(), axis=0), 2) / 9
        rms = np.sqrt(rms)
        sub_data["int_rms"] = rms

        # The standard deviation of all points of a single gland
        ls_mean = np.mean(sub_data[ls_col[:-1]].to_numpy(), axis=0)
        ls_std = np.sqrt(np.sum(np.pow(sub_data[ls_col[:-1]].to_numpy() - ls_mean, 2), axis=0) / 9)
        sub_data["left_skin_std"] = ls_std
        li_mean = np.mean(sub_data[li_col[:-1]].to_numpy(), axis=0)
        li_std = np.sqrt(np.sum(np.pow(sub_data[li_col[:-1]].to_numpy() - li_mean, 2), axis=0) / 9)
        sub_data["left_inte_std"] = li_std
        rs_mean = np.mean(sub_data[rs_col[:-1]].to_numpy(), axis=0)
        rs_std = np.sqrt(np.sum(np.pow(sub_data[rs_col[:-1]].to_numpy() - rs_mean, 2), axis=0) / 9)
        sub_data["right_skin_std"] = rs_std
        ri_mean = np.mean(sub_data[ri_col[:-1]].to_numpy(), axis=0)
        ri_std = np.sqrt(np.sum(np.pow(sub_data[ri_col[:-1]].to_numpy() - ri_mean, 2), axis=0) / 9)
        sub_data["right_inte_std"] = ri_std

        # Increased nipple temperature in the affected mammary gland in comparison with the average temperature of the gland
        ls_mean = np.mean(sub_data[ls_col[1:-1]].to_numpy(), axis=0)
        ls_comp = sub_data[ls_col[0]] - ls_mean
        sub_data["left_nipple_skin"] = ls_comp
        li_mean = np.mean(sub_data[li_col[1:-1]].to_numpy(), axis=0)
        li_comp = sub_data[li_col[0]] - li_mean
        sub_data["left_nipple_inte"] = li_comp
        rs_mean = np.mean(sub_data[rs_col[1:-1]].to_numpy(), axis=0)
        rs_comp = sub_data[rs_col[0]] - rs_mean
        sub_data["right_nipple_skin"] = rs_comp
        ri_mean = np.mean(sub_data[ri_col[1:-1]].to_numpy(), axis=0)
        ri_comp = sub_data[ri_col[0]] - ri_mean
        sub_data["right_nipple_inte"] = ri_comp

        data.iloc[index] = sub_data


def analysis(data):
    data = data[FEAT_COLUMNS].to_numpy()
    data = data[data[:, 0] == 0]

    analysis_res = {}
    for i in range(1, data.shape[1]):
        # plt.figure(figsize=(8, 6))
        # plt.hist(data[:, i], bins=30, color='skyblue', edgecolor='black')
        # plt.title(f'Histogram of {FEAT_COLUMNS[i]}')
        # plt.xlabel(FEAT_COLUMNS[i])
        # plt.ylabel('Value')
        # plt.grid(True)
        # plt.savefig(f'{FEAT_COLUMNS[i]}.png')
        analysis_res[FEAT_COLUMNS[i]] = THRESHOLD_COLUMNS[FEAT_COLUMNS[i]]

    with open("analysis_res.pkl", "wb") as f:
        pkl.dump(analysis_res, f)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-add", type=str, default="F:/T5_fintune_set/mwr_reg.csv")
    args = parser.parse_args()

    data_add = args.data_add
    data = pd.read_csv(data_add)
    # analysis(data)

    left_skin_colums = [col for col in COLUMNS if "L" in col and "sk" in col]
    left_inte_colums = [col for col in COLUMNS if "L" in col and "int" in col]
    right_skin_colums = [col for col in COLUMNS if "R" in col and "sk" in col]
    right_inte_colums = [col for col in COLUMNS if "R" in col and "int" in col]

    process_data(data, left_skin_colums, left_inte_colums, right_skin_colums, right_inte_colums)
    data.to_csv(data_add)
