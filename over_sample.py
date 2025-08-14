import pandas as pd

df = pd.read_csv("F:/T5_fintune_set/mwr_orin_processed.csv")

# counts = df['r:Th'].value_counts(normalize=True)
# counts_relation = {
#     3: int(counts[2] // counts[3]),
#     4: int(counts[2] // counts[4]),
#     5: int(counts[2] // counts[5]),
# }
# target_col = 'r:Th'

# for key in counts_relation.keys():
#     rows_to_repeat = df[df[target_col] == key].copy()
#     repeated_rows = pd.concat([rows_to_repeat] * counts_relation[key], ignore_index=True)
#     df = pd.concat([df, repeated_rows], ignore_index=True)

# df.to_csv('F:/T5_fintune_set/mwr_multcls_processed.csv', index=False)

counts = df["y_binary"].value_counts(normalize=True)
counts_relation = {0: int(counts[1] // counts[0])}
target_col = "y_binary"

for key in counts_relation.keys():
    rows_to_repeat = df[df[target_col] == key].copy()
    repeated_rows = pd.concat([rows_to_repeat] * counts_relation[key], ignore_index=True)
    df = pd.concat([df, repeated_rows], ignore_index=True)

df.to_csv("F:/T5_fintune_set/mwr_bincls_processed.csv", index=False)
