# =====================================================
# XAI COMPARISON FIXED - Hỗ trợ 3 Dataset
# Sửa lỗi LIME, DeepSHAP, CNN/LSTM
# =====================================================
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from pathlib import Path
import tensorflow as tf
import time
import warnings
warnings.filterwarnings('ignore')

tf.get_logger().setLevel('ERROR')

# ====================== PATHS & CONFIG ======================
DATA_DIR = Path(r"D:\luanvsn\.venv\final\data\preprocessed")
MODEL_DIR = Path("saved_models")
XAI_DIR = Path("xai_comparison_fixed")
XAI_DIR.mkdir(exist_ok=True)
(XAI_DIR / "global").mkdir(exist_ok=True)
(XAI_DIR / "local").mkdir(exist_ok=True)
(XAI_DIR / "comparison").mkdir(exist_ok=True)

DATASETS = [
    {"name": "CIC17",     "X_test": "preprocessed_cic17_X_test.npy",     "Y_test": "preprocessed_cic17_y_test.npy"},
    {"name": "NSL-KDD",   "X_test": "preprocessed_nsl-kdd_X_test.npy",   "Y_test": "preprocessed_nsl-kdd_y_test.npy"},
    {"name": "SIGNAL2022","X_test": "signal22_X_test.npy",               "Y_test": "signal22_y_test.npy"},
]

MODELS = ["RandomForest", "LightGBM", "AdaBoost", "MLP", "DNN", "CNN", "LSTM"]

N_GLOBAL = 200      # Giảm tạm để chạy nhanh hơn (có thể tăng sau)
N_LOCAL  = 3        # Số mẫu local (0,1,10)

comparison_table = []

print("=== XAI COMPARISON FIXED - ĐÃ SỬA LỖI ===\n")

for ds in DATASETS:
    dataset_name = ds["name"]
    print(f"\n{'#'*85}")
    print(f"DATASET: {dataset_name}")
    print(f"{'#'*85}")

    X_test = np.load(DATA_DIR / ds["X_test"])
    y_test = np.load(DATA_DIR / ds["Y_test"])
    if y_test.ndim > 1:
        y_test = np.argmax(y_test, axis=1)

    feature_names = [f"Feature_{i}" for i in range(X_test.shape[1])]

    for model_name in MODELS:
        print(f"\n→ {model_name} trên {dataset_name}")
        start_time = time.time()

        try:
            # Load Model
            if model_name in ["DNN", "CNN", "LSTM"]:
                model = tf.keras.models.load_model(MODEL_DIR / f"{dataset_name}_{model_name}.h5")
                X_input = X_test.reshape(X_test.shape[0], 1, X_test.shape[1]) if model_name in ["CNN", "LSTM"] else X_test
                is_deep = True
            else:
                with open(MODEL_DIR / f"{dataset_name}_{model_name}.pkl", "rb") as f:
                    model = pickle.load(f)
                X_input = X_test
                is_deep = False

            # Chọn Explainer
            if model_name in ["RandomForest", "LightGBM"]:
                explainer = shap.TreeExplainer(model)
                explainer_type = "TreeSHAP"
            elif is_deep:
                background = X_input[:50]   # Giảm background để nhanh
                explainer = shap.GradientExplainer(model, background)
                explainer_type = "DeepSHAP"
            else:
                background = X_input[:50]
                explainer = shap.KernelExplainer(model.predict if is_deep else model.predict_proba, background)
                explainer_type = "KernelSHAP"

            # ====================== GLOBAL SHAP ======================
            print(f"   → Global {explainer_type} ...")
            shap_values = explainer.shap_values(X_input[:N_GLOBAL])

            # Xử lý shap_values cho binary classification
            if isinstance(shap_values, list):
                sv_global = shap_values[1]   # Lấy class 1 (Attack)
            else:
                sv_global = shap_values

            # Global Plot
            plt.figure(figsize=(14, 9))
            shap.summary_plot(sv_global, X_input[:N_GLOBAL], feature_names=feature_names, show=False)
            plt.title(f"Global SHAP - {model_name} ({explainer_type}) - {dataset_name}")
            plt.savefig(XAI_DIR / "global" / f"{dataset_name}_{model_name}_global.png", dpi=280, bbox_inches='tight')
            plt.close()

            # ====================== LOCAL SHAP ======================
            print(f"   → Local SHAP cho {N_LOCAL} mẫu...")
            sample_indices = [0, 1, 10][:N_LOCAL]
            for idx in sample_indices:
                sv = sv_global[idx]
                base_value = explainer.expected_value[1] if hasattr(explainer.expected_value, '__len__') else explainer.expected_value

                shap.plots.waterfall(
                    shap.Explanation(values=sv, base_values=base_value, data=X_input[idx], feature_names=feature_names),
                    show=False
                )
                plt.title(f"Local SHAP - Sample {idx} - {model_name} - {dataset_name}")
                plt.savefig(XAI_DIR / "local" / f"{dataset_name}_{model_name}_local_sample{idx}.png", dpi=250, bbox_inches='tight')
                plt.close()

            # ====================== LIME ======================
            print(f"   → LIME Local...")
            lime_explainer = LimeTabularExplainer(
                X_input[:100],
                feature_names=feature_names,
                class_names=["Benign", "Attack"],
                mode="classification"
            )
            for idx in [0, 10]:
                exp = lime_explainer.explain_instance(
                    X_input[idx],
                    model.predict if is_deep else model.predict_proba,
                    num_features=15
                )
                # Sửa lỗi write() argument must be str
                with open(XAI_DIR / "local" / f"{dataset_name}_{model_name}_LIME_sample{idx}.txt", "w", encoding="utf-8") as f:
                    for feature, value in exp.as_list():
                        f.write(f"{feature}: {value}\n")
                exp.save_to_file(str(XAI_DIR / "local" / f"{dataset_name}_{model_name}_LIME_sample{idx}.html"))

            duration = round(time.time() - start_time, 1)
            comparison_table.append({
                "Dataset": dataset_name,
                "Model": model_name,
                "Explainer": explainer_type,
                "Global_SHAP": "✓",
                "Local_SHAP": "✓",
                "LIME": "✓",
                "Time(s)": duration
            })
            print(f"   ✓ Hoàn thành trong {duration}s")

        except Exception as e:
            print(f"   ✗ Lỗi: {str(e)}")
            comparison_table.append({
                "Dataset": dataset_name,
                "Model": model_name,
                "Explainer": "Error",
                "Time(s)": 0
            })

# ====================== LƯU BẢNG SO SÁNH ======================
df = pd.DataFrame(comparison_table)
df.to_excel(XAI_DIR / "comparison" / "XAI_Comparison_Fixed.xlsx", index=False)

print("\n" + "="*100)
print("HOÀN TẤT! ĐÃ SỬA LỖI")
print("="*100)
print(f"Kết quả lưu tại: {XAI_DIR}")
print("   • Global plots → xai_comparison_fixed/global/")
print("   • Local plots  → xai_comparison_fixed/local/")
print("   • Bảng so sánh → xai_comparison_fixed/comparison/XAI_Comparison_Fixed.xlsx")