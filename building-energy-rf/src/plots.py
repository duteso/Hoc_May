"""Tạo lại hình từ các bảng CSV, không cần huấn luyện lại."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TARGETS = {"tai_suoi_am": "Tải sưởi ấm", "tai_lam_mat": "Tải làm mát"}
COLORS = ["#087970", "#bd501f"]
MODELS = {
    "linear": "Tuyến tính", "cart": "Cây CART", "rf_base": "Rừng cơ sở",
    "rf_separate": "Hai rừng riêng", "rf_tuned": "Rừng theo CV",
}


def save_figure(fig, folder, filename):
    for axis in fig.axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e3e9ec")
    fig.savefig(folder / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_results(folder):
    scores = pd.read_csv(folder / "comparison.csv")
    test = scores[scores["split"] == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, (target, title) in zip(axes, TARGETS.items()):
        rows = test[test["target"] == target].sort_values("RMSE")
        colors = ["#087970" if name == "rf_tuned" else "#57738e" for name in rows.model]
        bars = axis.barh(rows.model.map(MODELS), rows.RMSE, color=colors, height=0.6)
        axis.bar_label(bars, fmt="%.3f", padding=4)
        axis.invert_yaxis()
        axis.margins(x=0.24)
        axis.set(title=title, xlabel="RMSE trên 154 mẫu kiểm tra · thấp hơn là tốt hơn")
    save_figure(fig, folder, "04_comparison.png")

    grid = pd.read_csv(folder / "tuning.csv")
    grid["max_depth"] = grid["max_depth"].astype(str)
    curve = grid.pivot(index="max_depth", columns="n_estimators", values="mean_rmse")
    depths = sorted(curve.index, key=lambda d: 999 if d == "unlimited" else int(d))
    curve = curve.loc[depths]
    curve.index = ["∞" if d == "unlimited" else str(d) for d in depths]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    curve.plot(ax=axes[0], marker=".", legend=False)
    axes[0].set(title="Toàn bộ độ sâu", xlabel="Độ sâu tối đa", ylabel="RMSE kiểm định chéo")
    axes[0].set_xticks(range(len(curve)), curve.index, fontsize=8)
    zoom = curve.iloc[4:]
    zoom.plot(ax=axes[1], marker=".")
    axes[1].set_xticks(range(len(zoom)), zoom.index, fontsize=8)
    axes[1].set(title="Chi tiết từ độ sâu 6", xlabel="Độ sâu tối đa")
    axes[1].legend(title="Số cây", ncol=2, fontsize=8)
    save_figure(fig, folder, "05_tuning.png")

    samples = pd.read_csv(folder / "comparison_predictions.csv")
    tuned = samples[samples.model == "rf_tuned"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for i, (target, title) in enumerate(TARGETS.items()):
        actual = tuned[f"{target}_actual"]
        predicted = tuned[f"{target}_predicted"]
        limits = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
        axes[0, i].scatter(actual, predicted, alpha=0.65, color=COLORS[i], s=19)
        axes[0, i].plot(limits, limits, ls="--", color="#26394c")
        axes[0, i].set(title=title, xlabel="Thực tế", ylabel="Dự đoán")
        axes[1, i].scatter(predicted, actual - predicted, alpha=0.65, color=COLORS[i], s=19)
        axes[1, i].axhline(0, ls="--", color="#26394c")
        axes[1, i].set(xlabel="Dự đoán", ylabel="Thực tế − dự đoán")
    save_figure(fig, folder, "06_residuals.png")

    groups = pd.read_csv(folder / "group_details.csv")
    baseline = groups[groups.model == "rf_base"]
    matrix = baseline.pivot(index="do_dac_tuong_doi", columns="target", values="RMSE")
    fig, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    matrix[list(TARGETS)].rename(columns=TARGETS).plot.bar(
        ax=axis, color=COLORS, width=0.75, rot=0
    )
    axis.set(title="Rừng cơ sở khi lần lượt giữ lại từng hình dạng",
             xlabel="Độ đặc tương đối của nhóm được giữ lại", ylabel="RMSE trên 64 mẫu")
    axis.legend(title=None)
    save_figure(fig, folder, "07_groups.png")


if __name__ == "__main__":
    plot_results(Path(__file__).resolve().parents[1] / "results")
