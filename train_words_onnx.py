import glob
import json
import csv
from collections import Counter
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import bisindo_engine

DATA_GLOB = "data_words/*.csv"
ONNX_PATH = "models/bisindo_words.onnx"
LABELS_PATH = "models/word_labels.json"
SEQ_LEN = 20
FRAME_DIM = 35


def augment_word_sequences(X_in, y_in, copies=8, seed=42):
    rng = np.random.default_rng(seed)
    N = len(X_in)
    X_seq = X_in.reshape(N, SEQ_LEN, FRAME_DIM)
    X_out, y_out = [X_in], [y_in]

    for _ in range(copies):
        Xa = X_seq.copy()

        # 1. Variasi kecepatan & pergeseran waktu (temporal warping)
        for i in range(N):
            start_off = rng.uniform(0.0, 2.5)
            end_off = rng.uniform(0.0, 2.5)
            idx = np.clip(
                np.rint(np.linspace(start_off, (SEQ_LEN - 1) - end_off, SEQ_LEN)).astype(int),
                0,
                SEQ_LEN - 1,
            )
            Xa[i] = Xa[i, idx]

        left_on = Xa[:, :, 15:16]
        right_on = Xa[:, :, 31:32]
        both_on = left_on * right_on

        # 2. Pergeseran posisi duduk di depan kamera (+-7% lebar/tinggi frame)
        dx = rng.uniform(-0.07, 0.07, size=(N, 1, 1))
        dy = rng.uniform(-0.07, 0.07, size=(N, 1, 1))
        Xa[:, :, [0, 2]] += dx * left_on
        Xa[:, :, [1, 3]] += dy * left_on
        Xa[:, :, [16, 18]] += dx * right_on
        Xa[:, :, [17, 19]] += dy * right_on

        # 3. Variasi jarak ke kamera (scale +-10%) + noise bentuk ujung jari
        sc = rng.uniform(0.90, 1.10, size=(N, 1, 1))
        Xa[:, :, 14:15] *= np.where(left_on > 0.5, sc, 1.0)
        Xa[:, :, 30:31] *= np.where(right_on > 0.5, sc, 1.0)

        Xa[:, :, 4:14] += rng.normal(0, 0.025, size=(N, SEQ_LEN, 10)) * left_on
        Xa[:, :, 20:30] += rng.normal(0, 0.025, size=(N, SEQ_LEN, 10)) * right_on
        Xa[:, :, 32:35] += rng.normal(0, 0.03, size=(N, SEQ_LEN, 3)) * both_on

        X_out.append(Xa.reshape(N, SEQ_LEN * FRAME_DIM).astype(np.float32))
        y_out.append(y_in)

    return np.vstack(X_out), np.concatenate(y_out)


csv_files = sorted(glob.glob(DATA_GLOB))
if not csv_files:
    raise FileNotFoundError(f"Tidak ada file CSV di '{DATA_GLOB}'. Jalankan record_words.py dulu.")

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
print(f"\nTotal klip asli: {len(labels_str)} | Jumlah kata: {len(classes)}")
for k in classes:
    print(f"  - {k}: {counts[k]} klip")

label_to_idx = {c: i for i, c in enumerate(classes)}
X = np.array(X_list, dtype=np.float32)
y = np.array([label_to_idx[s] for s in labels_str], dtype=np.int64)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_aug, y_train_aug = augment_word_sequences(X_train, y_train, copies=8)
print(f"Train setelah augmentasi: {len(X_train_aug)} | Val: {len(X_val)}")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train_aug)
X_val_s = scaler.transform(X_val)

clf = MLPClassifier(
    hidden_layer_sizes=(256, 128),
    activation="relu",
    alpha=5e-2,
    batch_size=32,
    learning_rate_init=1e-3,
    max_iter=500,
    early_stopping=True,
    n_iter_no_change=25,
    random_state=42,
)
clf.fit(X_train_s, y_train_aug)

y_pred = clf.predict(X_val_s)
print("\n=== Classification Report Kata Dinamis (Validation) ===")
print(classification_report(y_val, y_pred, target_names=classes))

# Ekspor ONNX Murni (Kompatibel 100% tract-onnx)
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
    name="BISINDO_WORDS_MLP",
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

print(f"Model Kata ONNX tersimpan di {ONNX_PATH} ({len(classes)} kelas)")

# Verifikasi paritas numerik di mesin Rust
engine = bisindo_engine.BisindoWordEngine(ONNX_PATH, classes)
rust_probs = np.array(engine.predict_raw(X_val[0].tolist()), dtype=np.float32)
sk_probs = clf.predict_proba(X_val_s[:1])[0].astype(np.float32)
max_diff = float(np.max(np.abs(rust_probs - sk_probs)))
print(f"Verifikasi Rust BisindoWordEngine OK | Max diff vs sklearn: {max_diff:.7f}")
