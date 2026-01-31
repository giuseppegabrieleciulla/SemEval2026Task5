from fileinput import filename
import pandas as pd
from sklearn.model_selection import GroupKFold

SEED = 2603
DIR_PATH = "finalDataset"
RRL_PERCENTAGE = 0.08

files = [f"fold_{i+1}.json" for i in range(5)]
files.append("train_hold_out.json")

for file in files:

    df = pd.read_json(f"{DIR_PATH}/{file}",orient="index")
    num_new_rows = int(len(df) * RRL_PERCENTAGE) // 6 * 6

    df_left = df.copy()
    df_right = df[['group_id','ending','homonym']].rename(columns={'group_id':'group_id_r', 'ending':'ending_r','homonym':'homonym_r'})

    df_mix = df_left.merge(df_right, how='cross')
    df_mix = df_mix[df_mix['group_id'] != df_mix['group_id_r']]
    df_mix = df_mix[df_mix['ending_r'] != ""]
    df_mix = df_mix[df_mix['homonym'] != df_mix['homonym_r']]

    df_new = df_mix.sample(n=num_new_rows, random_state=SEED)

    df_new["ending"] = df_new["ending_r"]
    df_new["average"] = 1.0
    df_new["stdev"] = 0.0
    df_new["choices"] = pd.Series([[1,1,1,1,1]] * len(df_new))
    df_new["nonsensical"] = pd.Series([[True, True, True, True, False]] * len(df_new))
    df_new["is_rrl"] = True

    df_new = df_new.drop(columns=['group_id_r', 'ending_r', 'homonym_r'])
    df = pd.concat([df, df_new], ignore_index=True)

    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    file_name = file.split(".")[0] + "_RRL.json"
    df.to_json(f"{DIR_PATH}/{file_name}", orient="index", indent=4)
