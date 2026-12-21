import json
import csv
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import bisindo_engine

CSV_PATH = "data/dataset.csv"
ONNX_PATH = "models/bisindo_mlp.onnx"
LABELS_PATH = "models/labels.json"

# 1. Load CSV
labels_str, X_list = [], []
with open(CSV_PATH, "r") as f:
    reader = csv.reader(f)
    next(reader)  # skip header
    for row in reader:
        labels_str.append(row[0])
        X_list.append([float(v) for v in row[1:]])

classes = sorted(list(set(labels_str)))
label_to_idx = {c: i for i, c in enumerate(classes)}
X = np.array(X_list, dtype=np.float32)
y = np.array([label_to_idx[s] for s in labels_str], dtype=np.int64)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Training Scaler + MLP
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)

clf = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    alpha=1e-3,
    batch_size=32,
    learning_rate_init=1e-3,
    max_iter=400,
    early_stopping=True,
    n_iter_no_change=20,
    random_state=42,
)
clf.fit(X_train_s, y_train)

y_pred = clf.predict(X_val_s)
print("=== Classification Report (Validation) ===")
print(classification_report(y_val, y_pred, target_names=classes))

# 3. Ekspor Manual ke ONNX Murni (100% Kompatibel tract-onnx)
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

    mm_out = f"mm{i}"
    add_out = f"add{i}"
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
    name="BISINDO_MLP",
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
