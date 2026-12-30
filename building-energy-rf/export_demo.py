"""Chạy sau khi huấn luyện để cập nhật trang HTML độc lập."""
import json
from pathlib import Path
import joblib
import pandas as pd

root = Path(__file__).resolve().parent
model = joblib.load(root / "results/random_forest_tuned.pkl")
data = pd.read_excel(root / "data/ENB2012_data.xlsx").iloc[:, :8].dropna()
data.columns = model.feature_names_in_
trees = []
for estimator in model.estimators_:
    tree = estimator.tree_
    nodes = []
    for i, feature in enumerate(tree.feature):
        if feature < 0:
            nodes.append([-1, *tree.value[i, :, 0].tolist()])
        else:
            nodes.append([int(feature), float(tree.threshold[i]), int(tree.children_right[i])])
    trees.append(nodes)

template = (root / "demo.template.html").read_text(encoding="utf8")
html = template.replace("/*FOREST*/", json.dumps(trees, separators=(",", ":")))
html = html.replace("/*SHAPES*/", json.dumps(data.iloc[:, :5].drop_duplicates().values.tolist()))
(root / "Demo.html").write_text(html, encoding="utf8")
print(len(trees), len(html))
# Đối chiếu toàn bộ dữ liệu với hàm dự đoán JavaScript nếu có Node.js.
import shutil
import subprocess
if shutil.which("node"):
    script = html.split("<script>")[1].split("// UI")[0]
    script += "console.log(JSON.stringify(" + json.dumps(data.values.tolist()) + ".map(predict)))"
    output = subprocess.check_output(["node"], input=script.encode())
    import numpy as np
    np.testing.assert_allclose(json.loads(output), model.predict(data), atol=1e-10, rtol=0)
    print("OK", len(data))
