import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SEED = 2603
DIR_PATH = "finalDataset"
TRAIN_SIZE = 0.85

df = pd.read_json(f"{DIR_PATH}/pretrain_distant_009.json", orient="index")

gss = GroupShuffleSplit(n_splits=1, train_size=TRAIN_SIZE, random_state=SEED)

train_idx, val_idx = next(gss.split(df, groups=df['group_id']))

train_df = df.iloc[train_idx].reset_index(drop=True)
validation_df = df.iloc[val_idx].reset_index(drop=True)

train_df.to_json(f"{DIR_PATH}/pretrain_distant_009_hold_out.json", orient="index", indent=4)
validation_df.to_json(f"{DIR_PATH}/validation_pretrain_distant_009_hold_out.json", orient="index", indent=4)