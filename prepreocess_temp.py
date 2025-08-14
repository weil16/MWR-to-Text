import pandas as pd
import pandas as pd
from scipy.optimize import curve_fit

SKIN_COLUMNS = [f"L{i} sk" for i in range(10)] + [f"R{i} sk" for i in range(10)]
DEPTH_COLUMNS = [f"L{i} int" for i in range(10)] + [f"R{i} int" for i in range(10)]
CONTROL_SKIN = ("T1 sk", "T2 sk")
CONTROL_DEPTH = ("T1 int", "T2 int")


data_add = "F:/T5_fintune_set/mwr_reg.csv"
data = pd.read_csv(data_add)
data = data.dropna()


def normalize_new(df: pd.DataFrame, label_tag: str, ref_label: str):
    def fit_and_transform(temp_col, control_col):
        k, b = curve_fit(lambda x, k, b: k * x + b, df[control_col], df[temp_col])[0]
        return df[temp_col] - (k * df[control_col] + b)

    for key in df.columns:
        if ("R" in key or "L" in key) and label_tag in key and "_" not in key:
            rename = key + "_process"
            df[rename] = fit_and_transform(key, ref_label).round(1)

    return df


def normalize_data(df):
    df = normalize_new(df, "int", "T1 int")
    df = normalize_new(df, "sk", "T1 sk")

    return df


data = normalize_data(data)
data.to_csv("F:/T5_fintune_set/mwr_orin_processed.csv")
