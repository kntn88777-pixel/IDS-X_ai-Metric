import pandas as pd
import numpy as np
import joblib
import os
import glob
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Đường dẫn gốc dữ liệu và thư mục lưu kết quả
BASE_DATA_PATH = 'D:\luanvsn\.venv\\final\data'
OUTPUT_DIR = os.path.join(BASE_DATA_PATH, 'preprocessed')

# Tạo thư mục lưu nếu chưa có
os.makedirs(OUTPUT_DIR, exist_ok=True)
print("Thư mục lưu kết quả:", OUTPUT_DIR)

print("Kiểm tra đường dẫn dữ liệu gốc:", BASE_DATA_PATH)
print("Tồn tại?", os.path.exists(BASE_DATA_PATH))

# Cấu hình 3 dataset
DATASETS = {
    'cic17': {
        'folder_name': 'cicids-17',
        'label_column_patterns': ['label', 'Label'],
        'benign_keywords': ['BENIGN', 'Normal', 'normal', 'benign'],
        'drop_early_columns': [
            'flow id', 'source ip', 'destination ip', 'timestamp',
            'source port', 'destination port', 'protocol'
        ],
        'encoding': 'latin1',
        'no_header': False,
    },
    'nsl-kdd': {
        'folder_name': 'nsl-kdd',
        'benign_keywords': ['normal'],
        'encoding': 'utf-8',
        'no_header': True,
    },
    'signal22': {
        'folder_name': 'Simargl2022',
        'label_column_patterns': ['anomaly'],
        'benign_keywords': ['normal', 'benign', 'good', 'non-attack', 'no attack', '0', 'false', 'no anomaly', '0.0'],
        'encoding': 'utf-8',
        'no_header': False,
    }
}

K_FEATURES = 30
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ======================
# VÒNG LẶP XỬ LÝ
# ======================
for DATASET_KEY, config in DATASETS.items():
    print(f"\n{'=' * 90}")
    print(f"   XỬ LÝ: {DATASET_KEY.upper()}")
    print(f"{'=' * 90}\n")

    DATA_FOLDER = os.path.join(BASE_DATA_PATH, config['folder_name'])
    if not os.path.exists(DATA_FOLDER):
        print(f"Folder không tồn tại: {DATA_FOLDER}")
        continue

    OUTPUT_PREFIX = f"preprocessed_{DATASET_KEY}"

    # Tìm file
    patterns = [os.path.join(DATA_FOLDER, '*.csv'), os.path.join(DATA_FOLDER, '*.txt')]
    all_files = [f for pat in patterns for f in glob.glob(pat)]

    if not all_files:
        print("Không tìm thấy file")
        continue

    print(f"Found {len(all_files)} files:")
    for f in sorted(all_files):
        print("  -", os.path.basename(f))

    dfs = []
    for file_path in all_files:
        print(f"\nLoading {os.path.basename(file_path)} ...")
        try:
            df_temp = pd.read_csv(
                file_path,
                encoding=config['encoding'],
                engine='python',
                on_bad_lines='skip',
                header=None if config.get('no_header', False) else 0
            )
            if not config.get('no_header', False):
                df_temp.columns = df_temp.columns.str.strip().str.lower()
            print(f"  → OK! {len(df_temp):,} rows | {len(df_temp.columns)} cols")
            dfs.append(df_temp)
        except Exception as e:
            print(f"  → Lỗi: {e}")

    if not dfs:
        continue

    df = pd.concat(dfs, ignore_index=True, sort=False)
    print(f"Tổng rows: {len(df):,}")

    # Xử lý đặc biệt NSL-KDD
    if DATASET_KEY == 'nsl-kdd':
        nsl_columns = [
            'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land',
            'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in', 'num_compromised',
            'root_shell', 'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
            'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count',
            'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
            'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
            'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
            'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
            'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label'
        ]
        actual_cols = len(df.columns)
        if actual_cols in (42, 43):
            if actual_cols == 43:
                df = df.iloc[:, :42]
                print("→ Bỏ cột cuối thừa (43 → 42 cột)")
            df.columns = nsl_columns
            print("→ Đã gán tên cột chuẩn NSL-KDD")

            categorical_cols = ['protocol_type', 'service', 'flag']
            present_cats = [c for c in categorical_cols if c in df.columns]
            if present_cats:
                df = pd.get_dummies(df, columns=present_cats, drop_first=True)
                print(f"→ One-hot encoded {len(present_cats)} cột categorical")
        else:
            print(f"→ Số cột lạ ({actual_cols}) → không gán tên")

    # Drop metadata nếu có
    drop_cols = config.get('drop_early_columns', [])
    if drop_cols:
        drop_cols = [c for c in drop_cols if c in df.columns]
        if drop_cols:
            df.drop(columns=drop_cols, inplace=True)
            print(f"Dropped {len(drop_cols)} metadata columns")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    # Tìm label
    label_col = None
    if DATASET_KEY == 'signal22':
        if 'anomaly' in df.columns:
            label_col = 'anomaly'
    elif DATASET_KEY == 'nsl-kdd':
        if 'label' in df.columns:
            label_col = 'label'
    else:  # CIC-17
        for pat in config['label_column_patterns']:
            candidates = [c for c in df.columns if pat.lower() in c.lower()]
            if candidates:
                label_col = candidates[0]
                break

    if label_col is None:
        print("→ Không tìm thấy cột label")
        print("Cột hiện có:", df.columns.tolist())
        continue

    print(f"→ Label column: '{label_col}'")

    print("\nPhân bố label gốc:")
    print(df[label_col].value_counts(dropna=False).head(15))

    # Binary label
    if DATASET_KEY == 'signal22':
        # Dùng trực tiếp giá trị số nếu có (0.0 = benign)
        if df[label_col].dtype in ['float64', 'float32']:
            df['binary_label'] = (df[label_col] != 0.0).astype(np.int8)
        else:
            label_values = df[label_col].astype(str).str.strip().str.lower()
            benign_mask = label_values.isin([kw.lower() for kw in config['benign_keywords']])
            df['binary_label'] = (~benign_mask).astype(np.int8)
    else:
        label_values = df[label_col].astype(str).str.strip().str.lower()
        benign_mask = label_values.isin([kw.lower() for kw in config['benign_keywords']])
        df['binary_label'] = (~benign_mask).astype(np.int8)

    print("\nPhân bố binary_label (0: Benign, 1: Attack):")
    print(df['binary_label'].value_counts(normalize=True).mul(100).round(2).to_string())

    df.drop(columns=[label_col], inplace=True)

    # Xử lý categorical trước khi ép float
    object_cols = df.select_dtypes(include=['object']).columns.tolist()
    if object_cols:
        print(f"→ Phát hiện {len(object_cols)} cột string: {object_cols}")
        df.drop(columns=object_cols, inplace=True)
        print(f"→ Đã drop {len(object_cols)} cột string")

    # Numeric columns
    num_cols = [c for c in df.columns if c != 'binary_label']
    df[num_cols] = df[num_cols].astype(np.float32)

    X = df[num_cols].reset_index(drop=True)
    y = df['binary_label'].values

    print(f"\nX shape: {X.shape} | y shape: {y.shape}")

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    k_actual = min(K_FEATURES, X.shape[1])
    selector = SelectKBest(chi2, k=k_actual)
    X_selected = selector.fit_transform(X_scaled, y)

    selected_features = X.columns[selector.get_support()].tolist()
    print(f"Selected {len(selected_features)} features")

    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    # LƯU VÀO THƯ MỤC preprocessed
    base_path = os.path.join(OUTPUT_DIR, OUTPUT_PREFIX)
    np.save(f'{base_path}_X_train.npy', X_train_res.astype(np.float32))
    np.save(f'{base_path}_X_test.npy', X_test.astype(np.float32))
    np.save(f'{base_path}_y_train.npy', y_train_res.astype(np.int8))
    np.save(f'{base_path}_y_test.npy', y_test.astype(np.int8))

    joblib.dump(selected_features, f'{base_path}_selected_features.pkl')
    joblib.dump(scaler, f'{base_path}_scaler.pkl')
    joblib.dump(selector, f'{base_path}_selector.pkl')

    print(f"\nHOÀN THÀNH {DATASET_KEY.upper()}!")
    print(f"Files đã lưu vào: {OUTPUT_DIR}")
    print(f"Prefix: {OUTPUT_PREFIX}_*")
    print("-" * 90)

print("\nXONG HẾT 3 DATASET! Kiểm tra thư mục D:\luanvsn\.venv\\final\data")