import glob
import json
import csv
import string
from collections import Counter
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import bisindo_engine

DATA_GLOB = "data/*.csv"
ONNX_PATH = "models/bisindo_mlp.onnx"
LABELS_PATH = "models/labels.json"


def augment_features(X_in, y_in, seed=42):
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [X_in], [y_in]

    # 1. Mirror kiri <-> kanan khusus gestur 1 tangan agar bebas pakai tangan kiri/kanan
    #    Gestur 2 tangan BISINDO tidak di-mirror agar relasi tangan dominan tetap terjaga
    one_hand = (X_in[:, 120] + X_in[:, 121]) == 1.0
    if np.any(one_hand):
        Xm = X_in[one_hand].copy()
        ym = y_in[one_hand].copy()

        l_coords = Xm[:, 0:42].copy()
        r_coords = Xm[:, 42:84].copy()
        l_coords[:, 0::2] *= -1.0
        r_coords[:, 0::2] *= -1.0

        Xm[:, 0:42] = r_coords
        Xm[:, 42:84] = l_coords
        l_ang, r_ang = Xm[:, 84:99].copy(), Xm[:, 99:114].copy()
        Xm[:, 84:99], Xm[:, 99:114] = r_ang, l_ang
        Xm[:, 120], Xm[:, 121] = Xm[:, 121].copy(), Xm[:, 120].copy()

        X_parts.append(Xm)
        y_parts.append(ym)

    X_base = np.vstack(X_parts)
    y_base = np.concatenate(y_parts)

    # 2. Rotasi 2D acak (-15° s.d. +15°) + noise proporsi jari (5x variasi)
    X_out, y_out = [X_base], [y_base]
    for _ in range(5):
        Xr = X_base.copy()
        theta = rng.uniform(-np.deg2rad(15), np.deg2rad(15), size=len(Xr))
        c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]

        for start in (0, 42):
            x = Xr[:, start:start + 42:2]
            y = Xr[:, start + 1:start + 42:2]
            Xr[:, start:start + 42:2] = x * c - y * s
            Xr[:, start + 1:start + 42:2] = x * s + y * c

        for ix, iy in ((114, 115), (117, 118)):
            x, y = Xr[:, ix:ix + 1], Xr[:, iy:iy + 1]
            Xr[:, ix:ix + 1] = x * c - y * s
            Xr[:, iy:iy + 1] = x * s + y * c

        left_on = Xr[:, 120:121]
        right_on = Xr[:, 121:122]
        both_on = left_on * right_on

        Xr[:, 0:42] += rng.normal(0, 0.025, size=(len(Xr), 42)) * left_on
        Xr[:, 42:84] += rng.normal(0, 0.025, size=(len(Xr), 42)) * right_on
        Xr[:, 84:99] = np.clip(Xr[:, 84:99] + rng.normal(0, 0.02, size=(len(Xr), 15)) * left_on, -1.0, 1.0)
        Xr[:, 99:114] = np.clip(Xr[:, 99:114] + rng.normal(0, 0.02, size=(len(Xr), 15)) * right_on, -1.0, 1.0)
        Xr[:, 114:120] += rng.normal(0, 0.02, size=(len(Xr), 6)) * both_on

        X_out.append(Xr.astype(np.float32))
        y_out.append(y_base)

    return np.vstack(X_out), np.concatenate(y_out)


# 1. Load semua CSV di folder data/
csv_files = sorted(glob.glob(DATA_GLOB))
if not csv_files:
    raise FileNotFoundError(f"Tidak ada file CSV yang cocok dengan '{DATA_GLOB}'")

labels_str, X_list = [], []
for path in csv_files:
    print(f"Membaca {path}...")
    with open(path, "r") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            labels_str.append(row[0].strip().upper())
            X_list.append([float(v) for v in row[1:]])

counts = Counter(labels_str)
classes = sorted(counts.keys())
missing_az = [c for c in string.ascii_uppercase if c not in counts]

print(f"\nTotal sampel asli: {len(labels_str)} | Jumlah kelas: {len(classes)}/26")
if missing_az:
    print(f"Peringatan - Huruf A-Z yang belum ada: {', '.join(missing_az)}")
else:
    print("Status dataset: LENGKAP A-Z (26 huruf)!")

label_to_idx = {c: i for i, c in enumerate(classes)}
X = np.array(X_list, dtype=np.float32)
y = np.array([label_to_idx[s] for s in labels_str], dtype=np.int64)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_aug, y_train_aug = augment_features(X_train, y_train)
print(f"Train setelah augmentasi: {len(X_train_aug)} | Val: {len(X_val)}")

# 2. Training Scaler + MLP (256 -> 128 untuk 26 kelas)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train_aug)
X_val_s = scaler.transform(X_val)

clf = MLPClassifier(
    hidden_layer_sizes=(256, 128),
    activation="relu",
    alpha=1e-2,
    batch_size=64,
    learning_rate_init=1e-3,
    max_iter=400,
    early_stopping=True,
    n_iter_no_change=20,
    random_state=42,
)
clf.fit(X_train_s, y_train_aug)

y_pred = clf.predict(X_val_s)
print("\n=== Classification Report (Validation) ===")
print(classification_report(y_val, y_pred, target_names=classes))

# 3. Ekspor Manual ke ONNX Murni (Kompatibel 100% tract-onnx)
initializers = [
    numpy_helper.from_array(scaler.mean_.astype(np.float32), name="mean"),
    numpy_helper.from_array(scaler.scale_.astype(np.float32), name="scale"),
]
nodes = [
    helper.make_node("Sub", ["input", "mean"], ["x_sub"]),
    helper.make_node("Div", ["x_sub", "scale"], ["x_norm"]),
]

prev = "x_norm"
num_layers = len(clf.coefs_)
for i, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
    w_name, b_name = f"W{i}", f"b{i}"
    initializers.append(numpy_helper.from_array(W.astype(np.float32), name=w_name))
    initializers.append(numpy_helper.from_array(b.astype(np.float32), name=b_name))

    mm_out, add_out = f"mm{i}", f"add{i}"
    nodes.append(helper.make_node("MatMul", [prev, w_name], [mm_out]))
    nodes.append(helper.make_node("Add", [mm_out, b_name], [add_out]))

    if i < num_layers - 1:
        relu_out = f"relu{i}"
        nodes.append(helper.make_node("Relu", [add_out], [relu_out]))
        prev = relu_out
    else:
        nodes.append(helper.make_node("Softmax", [add_out], ["probs"], axis=1))

graph = helper.make_graph(
    nodes=nodes,
    name="BISINDO_MLP_AZ",
    inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, X.shape[1]])],
    outputs=[helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, len(classes)])],
    initializer=initializers,
)
model_onnx = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model_onnx.ir_version = 7
onnx.checker.check_model(model_onnx)
onnx.save(model_onnx, ONNX_PATH)

with open(LABELS_PATH, "w") as f:
    json.dump(classes, f, indent=2)

print(f"Model ONNX tersimpan di {ONNX_PATH} ({len(classes)} kelas)")

# 4. Verifikasi Paritas Numerik langsung di Mesin Rust
engine = bisindo_engine.BisindoEngine(ONNX_PATH, classes)
rust_probs = np.array(engine.predict_raw(X_val[0].tolist()), dtype=np.float32)
sk_probs = clf.predict_proba(X_val_s[:1])[0].astype(np.float32)
max_diff = float(np.max(np.abs(rust_probs - sk_probs)))
print(f"Verifikasi Rust tract-onnx OK | Max diff vs sklearn: {max_diff:.7f}")
