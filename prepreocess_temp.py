import pandas as pd
from tqdm import tqdm
import pandas as pd

SKIN_COLUMNS = [f"L{i} sk" for i in range(10)] + [f"R{i} sk" for i in range(10)]
DEPTH_COLUMNS = [f"L{i} int" for i in range(10)] + [f"R{i} int" for i in range(10)]
CONTROL_SKIN = ("T1 sk", "T2 sk")
CONTROL_DEPTH = ("T1 int", "T2 int")


data_add = 'F:/T5_fintune_set/mwr_orin_processed.csv'
data = pd.read_csv(data_add)
data = data.dropna()

feature_cols = [col for col in data.columns if col.endswith('int') or col.endswith('sk')]
features = data[feature_cols]

process_data = []
for i in tqdm(range(len(data))):
    sub_data = data.iloc[i].copy()
    processed_row = {}
    for skin_col in SKIN_COLUMNS:
        rename = skin_col + 'process'
        processed_row[rename] = (sub_data[skin_col] - sub_data[CONTROL_SKIN[0]]) / (sub_data[CONTROL_SKIN[1]] - sub_data[CONTROL_SKIN[0]]) if (sub_data[CONTROL_SKIN[1]] - sub_data[CONTROL_SKIN[0]]) != 0 else None
    for dep_col in DEPTH_COLUMNS:
        rename = dep_col + 'process'
        processed_row[rename] = (sub_data[dep_col] - sub_data[CONTROL_DEPTH[0]]) / (sub_data[CONTROL_DEPTH[1]] - sub_data[CONTROL_DEPTH[0]]) if (sub_data[CONTROL_DEPTH[1]] - sub_data[CONTROL_DEPTH[0]]) != 0 else None
    process_data.append(processed_row)
processed_data = pd.DataFrame(process_data)
data = pd.concat([data, processed_data], axis=1)
data = data.dropna()
data.to_csv('F:/T5_fintune_set/mwr_orin_processed.csv')