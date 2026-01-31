from fileinput import filename
import pandas as pd
from sklearn.model_selection import GroupKFold

SEED = 2603
DIR_PATH = "finalDataset"

df_bt = pd.read_json(f"{DIR_PATH}/train_BT.json",orient="index")

files = [f"fold_{i+1}.json" for i in range(5)]
files.append("train_hold_out.json")

for file in files:

    df = pd.read_json(f"{DIR_PATH}/{file}",orient="index")
    df["is_bt"] = False
    df_samples = df['sample_id'].unique()

    df_new = df_bt[df_bt['sample_id'].isin(df_samples)].copy()
    df_new["contains_homonym"] = df_new.apply(lambda x: x["homonym"] in x["sentence"], axis=1)
    df_new = df_new[df_new["contains_homonym"] == True]
    df_new["is_bt"] = True

    if 'group_id' in df.columns:
        group_map = df.set_index('sample_id')['group_id']
        df_new['group_id'] = df_new['sample_id'].map(group_map)

    if 'is_rrl' in df.columns:
        is_rrl_map = df.set_index('sample_id')['is_rrl']
        df_new['is_rrl'] = df_new['sample_id'].map(is_rrl_map)

    if 'fold' in df.columns:
        fold_map = df.set_index('sample_id')['fold']
        df_new['fold'] = df_new['sample_id'].map(fold_map)

    df = pd.concat([df, df_new], ignore_index=True)

    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    file_name = file.split(".")[0] + "_BT.json"
    df.to_json(f"{DIR_PATH}/{file_name}", orient="index", indent=4)