import pandas as pd

DIR_PATH = "finalDataset"

train_df = pd.read_json(f"{DIR_PATH}/train.json",orient="index")

train_df['group_id'] = train_df.index // 6
train_df['is_rrl'] = False

train_df.to_json(f"{DIR_PATH}/train_grouped.json",orient="index",indent=4)