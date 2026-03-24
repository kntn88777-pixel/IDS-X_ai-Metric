# =====================================================
# XAI METRICS FILE (SEPARATE) - SHAP + LIME EVALUATION
# =====================================================

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from pathlib import Path
import tensorflow as tf
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
import warnings

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# ================= PATH =================
DATA_DIR = Path(r"D:\luanvsn\.venv\final\data\preprocessed")
MODEL_DIR = Path("saved_models")
SAVE_DIR = Path("metric")

SAVE_DIR.mkdir(exist_ok=True)

DATASETS = [
    {"name": "SIGNAL2022", "X_test": "signal22_X_test.npy", "Y_test": "signal22_y_test.npy"},
]

MODELS = ["RandomForest", "LightGBM", "AdaBoost", "MLP", "DNN", "CNN"]

# ================= CONFIG =================
N_SAMPLES = 20
N_PERTURB = 100
NOISE = 0.03

# ================= METRIC FUNCTIONS =================

def simplicity(w):
    return np.count_nonzero(w) / len(w)

def complexity(w):
    return np.count_nonzero(w)

def coverage(w):
    return np.count_nonzero(w) / len(w)

def precision(w):
    return np.sum(np.abs(w) > 0.01) / len(w)

def robustness(p1, p2):
    return np.linalg.norm(p1 - p2)

def deletion_metric(model, x, w):
    x = x.flatten()
    order = np.argsort(-np.abs(w))
    scores = []

    for i in range(len(w)):
        x_mod = x.copy()
        x_mod[order[:i]] = 0
        scores.append(model(x_mod.reshape(1, -1))[0].max())

    return np.mean(scores)

def insertion_metric(model, x, w):
    base = np.zeros_like(x)
    order = np.argsort(-np.abs(w))
    scores = []

    for i in range(len(w)):
        x_mod = base.copy()
        x_mod[order[:i]] = x[order[:i]]
        scores.append(model(x_mod.reshape(1, -1))[0].max())

    return np.mean(scores)

# ================= MAIN =================

print("=== XAI METRIC FILE ===")

for ds in DATASETS:
    dataset_name = ds["name"]
    print(f"\nDATASET: {dataset_name}")

    X_test = np.load(DATA_DIR / ds["X_test"])
    y_test = np.load(DATA_DIR / ds["Y_test"])

    if y_test.ndim > 1:
        y_test = np.argmax(y_test, axis=1)

    feature_names = [f"F{i}" for i in range(X_test.shape[1])]

    for model_name in MODELS:
        print(f"\n→ {model_name}")

        try:
            is_deep = False
            needs_3d = False

            # LOAD MODEL
            if model_name in ["DNN", "CNN"]:
                model = tf.keras.models.load_model(MODEL_DIR / f"{dataset_name}_{model_name}.h5")
                is_deep = True

                if model_name == "CNN":
                    needs_3d = True

            else:
                with open(MODEL_DIR / f"{dataset_name}_{model_name}.pkl", "rb") as f:
                    model = pickle.load(f)

            # PREDICT WRAPPER
            def predict_fn(X):
                if needs_3d:
                    X = X.reshape((X.shape[0], 1, X.shape[1]))

                if not is_deep:
                    if hasattr(model, "predict_proba"):
                        return model.predict_proba(X)
                    else:
                        preds = model.predict(X)
                        return np.eye(len(np.unique(y_test)))[preds]

                preds = model.predict(X, verbose=0)

                if preds.shape[1] == 1:
                    preds = np.hstack([1 - preds, preds])

                return preds

            # SHAP
            if model_name in ["RandomForest", "LightGBM"]:
                explainer = shap.TreeExplainer(model)
            else:
                explainer = shap.KernelExplainer(predict_fn, X_test[:50])

            # LIME
            lime_exp = LimeTabularExplainer(
                X_test[:100],
                feature_names=feature_names,
                mode="classification"
            )

            rows = []

            indices = np.random.choice(len(X_test), N_SAMPLES, replace=False)

            for idx in indices:
                x = X_test[idx:idx+1]

                probs = predict_fn(x)[0]
                cls = int(np.argmax(probs))

                row = {"Model": model_name}

                # SHAP
                try:
                    sv = explainer.shap_values(x)
                    sv = sv[1] if isinstance(sv, list) else sv
                    sv = sv.flatten()

                    row["simplicity_shap"] = simplicity(sv)
                    row["complexity_shap"] = complexity(sv)
                    row["coverage_shap"] = coverage(sv)
                    row["precision_shap"] = precision(sv)

                    row["deletion_shap"] = deletion_metric(predict_fn, x[0], sv)
                    row["insertion_shap"] = insertion_metric(predict_fn, x[0], sv)

                except:
                    pass

                # LIME
                try:
                    exp = lime_exp.explain_instance(x[0], predict_fn)
                    lime_dict = dict(exp.as_list())

                    w = np.zeros(len(feature_names))
                    for k, v in lime_dict.items():
                        try:
                            idx_feat = int(k.split("F")[1].split()[0])
                            w[idx_feat] = v
                        except:
                            continue

                    row["simplicity_lime"] = simplicity(w)
                    row["complexity_lime"] = complexity(w)
                    row["coverage_lime"] = coverage(w)
                    row["precision_lime"] = precision(w)

                    row["deletion_lime"] = deletion_metric(predict_fn, x[0], w)
                    row["insertion_lime"] = insertion_metric(predict_fn, x[0], w)

                except:
                    pass

                # ROBUSTNESS
                noise = np.random.normal(0, NOISE, x.shape)
                x_noisy = x + noise

                p1 = predict_fn(x)[0]
                p2 = predict_fn(x_noisy)[0]

                row["robustness"] = robustness(p1, p2)

                rows.append(row)

            df = pd.DataFrame(rows)

            save_path = SAVE_DIR / f"{dataset_name}_{model_name}.xlsx"
            df.to_excel(save_path, index=False)

            # ================= PLOT =================
            df_mean = df.mean(numeric_only=True)

            plt.figure(figsize=(10, 5))
            df_mean.plot(kind="bar")
            plt.title(f"{dataset_name} - {model_name}")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(SAVE_DIR / f"{dataset_name}_{model_name}.png")
            plt.close()

            print(f" ✓ Saved: {save_path}")

        except Exception as e:
            print(" ✗ Error:", e)

print("\nDONE METRIC FILE")