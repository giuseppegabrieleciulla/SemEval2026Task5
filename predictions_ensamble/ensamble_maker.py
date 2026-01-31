import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
import numpy as np
from scipy.optimize import minimize
from scipy.optimize import differential_evolution

df_dev = pd.read_json(Path("./predictions_ensamble/dev.json"), orient="index")
df_dev["id"] = df_dev.index
df_dev["id"] = df_dev["id"].astype(int)

names = ["giuseppe", "lorenzo", "andrea", "vito"]
names = ["lorenzo", "andrea"]
PREFIX="LA_"

dfs_dev = {}
dfs_test = {}

ens_dev_preds = []
ens_test_preds = []

for name in names:
    dfs_dev[name] = pd.read_json(Path(f"./predictions_ensamble/predictions_dev_{name}.jsonl"), lines=True,orient="records")
    dfs_dev[name]["id"] = dfs_dev[name]["id"].astype(int)

    dfs_test[name] = pd.read_json(Path(f"./predictions_ensamble/predictions_test_{name}.jsonl"), lines=True,orient="records")
    dfs_test[name]["id"] = dfs_test[name]["id"].astype(int)

    merged_df = pd.merge(dfs_dev[name], df_dev, on="id", how="inner")

    prediction = merged_df["prediction"].to_numpy()
    average = merged_df["average"].to_numpy()
    stdev = merged_df["stdev"].to_numpy().clip(min=1)

    ens_dev_preds.append(prediction)
    ens_test_preds.append(dfs_test[name]["prediction"].to_numpy())

    spearman,_ = spearmanr(average, prediction)
    accuracy_wsd = np.mean(np.abs(average - prediction) < stdev)

    prediction = prediction.clip(min=1.99,max=4.01)

    spearman_clipped,_ = spearmanr(average, prediction)
    accuracy_wsd_clipped = np.mean(np.abs(average - prediction) < stdev)
    print(f"{name.title():15} | Accuracy WSD: {accuracy_wsd} | Accuracy WSD (Clip): {accuracy_wsd_clipped}")
    print(f"{name.title():15} | Spearman:     {spearman} | Spearman (Clip):     {spearman_clipped}")
    print(f"")




y_true = df_dev["average"].to_numpy()
y_stdev = df_dev["stdev"].to_numpy().clip(min=1)
test_ids = dfs_test[names[0]]["id"].to_numpy()

X_dev = np.column_stack(ens_dev_preds)
X_test = np.column_stack(ens_test_preds)

def get_weighted_prediction(weights, predictions):
    w_pos = np.abs(weights)
    if np.sum(w_pos) == 0:
        return np.average(predictions, axis=1)
    w_norm = w_pos / np.sum(w_pos)
    final_pred = np.average(predictions, axis=1, weights=w_norm)
    return final_pred.clip(min=1.99, max=4.01)

def negative_spearman_loss(weights, predictions, targets, stdevs):
    final_pred = get_weighted_prediction(weights, predictions)
    score, _ = spearmanr(targets, final_pred)
    return -score


def negative_accuracy_wsd_loss(weights, predictions, targets, stdevs):
    final_pred = get_weighted_prediction(weights, predictions)
    acc = np.mean(np.abs(targets - final_pred) < stdevs)
    return -acc

def negative_combined_loss(weights, predictions, targets, stdevs):
    final_pred = get_weighted_prediction(weights, predictions)
    
    sp_score, _ = spearmanr(targets, final_pred)
    
    acc_score = np.mean(np.abs(targets - final_pred) < stdevs)
    
    return -(sp_score + acc_score) / 2

for OPTIMIZER in ["nelder_mead", "differential_evolution"]:
    for LOSS_TYPE in ["spearman", "accuracy", "combined"]:
        print(f"\n" + "="*(20-len(LOSS_TYPE + OPTIMIZER)//2) + f" ENSEMBLE OPTIMIZATION ({OPTIMIZER} - {LOSS_TYPE}) " + "="*(19-len(LOSS_TYPE + OPTIMIZER)//2))
        loss_functions = {
            "spearman": negative_spearman_loss,
            "accuracy": negative_accuracy_wsd_loss,
            "combined": negative_combined_loss
        }

        selected_loss = loss_functions[LOSS_TYPE]

        init_weights = [1/len(names)] * len(names)

        if(OPTIMIZER == "nelder_mead"):
            res = minimize(
                selected_loss, 
                init_weights, 
                args=(X_dev, y_true, y_stdev), 
                method='Nelder-Mead',
                options={'xatol': 1e-4, 'fatol': 1e-4, 'maxiter': 100000}
            )
        else:
            bounds = [(0, 1)] * len(names)
            res = differential_evolution(
                selected_loss,
                bounds,
                args=(X_dev, y_true, y_stdev),
                strategy='best1bin',
                maxiter=100000,
                popsize=15,
                tol=0.0001,
                mutation=(0.5, 1),
                recombination=0.7,
                seed=2306
            )

        best_weights_raw = np.abs(res.x)
        best_weights = best_weights_raw / np.sum(best_weights_raw)

        print(f"Optimal Weights found:")
        for name, w in zip(names, best_weights):
            print(f"  {name.title():10}: {w:.4f}")


        ens_pred_dev = np.average(X_dev, axis=1, weights=best_weights)
        ens_pred_dev = ens_pred_dev

        ens_spearman, _ = spearmanr(y_true, ens_pred_dev)
        ens_acc_wsd = np.mean(np.abs(y_true - ens_pred_dev) < y_stdev)

        ens_pred_dev = ens_pred_dev.clip(min=1.99, max=4.01)
        ens_spearman_clip, _ = spearmanr(y_true, ens_pred_dev)
        ens_acc_wsd_clip = np.mean(np.abs(y_true - ens_pred_dev) < y_stdev)

        print("-" * 65)
        print(f"{'ENSEMBLE':15} | Acc WSD  | {ens_acc_wsd:.4f}")
        print(f"{'ENSEMBLE':15} | Spearman | {ens_spearman:.4f}")
        print(f"{'ENSEMBLE':15} | Acc WSD (Clip)  | {ens_acc_wsd_clip:.4f}")
        print(f"{'ENSEMBLE':15} | Spearman (Clip) | {ens_spearman_clip:.4f}")
        print("=" * 65)

        ens_pred_test = np.average(X_test, axis=1, weights=best_weights)
        ens_pred_test = ens_pred_test.clip(min=1.99, max=4.01)

        df_submission = pd.DataFrame({
            "id": test_ids,
            "prediction": ens_pred_test
        })
        output_path = Path(f"./predictions_ensamble/{PREFIX}submission_ensemble_{OPTIMIZER}_{LOSS_TYPE}.jsonl")
        df_submission.to_json(output_path, orient="records", lines=True)