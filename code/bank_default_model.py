# -*- coding: utf-8 -*-
"""
银行零售客户违约识别：决策树 vs 逻辑回归
教学演示虚构数据，非真实统计
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

# ---------- 路径 ----------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "bank_customers.csv")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

# ---------- 中文字体 ----------
rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
rcParams["axes.unicode_minus"] = False

# ---------- 1. 读取与目标列 ----------
df = pd.read_csv(DATA)
TARGET = "is_default"
DROP = ["customer_id", "risk_level"]          # 编号无意义；risk_level 直接泄露答案

y = df[TARGET].astype(int)
X = df.drop(columns=DROP + [TARGET])

num_cols = ["age", "account_age_months", "product_count", "balance",
            "avg_monthly_spend", "loan_flag", "overdue_count"]
cat_cols = ["gender", "city"]

print("样本数:", len(df), "| 违约客户:", int(y.sum()),
      "| 违约率: {:.1%}".format(y.mean()))
print("缺失值:\n", df[num_cols + cat_cols].isna().sum()[lambda s: s > 0].to_string())

# ---------- 2. 预处理 ----------
# 数值列中位数填充；类别列众数填充
pre_tree = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])
pre_lr = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])

# ---------- 3. 模型 ----------
models = {
    "决策树": Pipeline([
        ("pre", pre_tree),
        ("clf", DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                       class_weight="balanced",
                                       random_state=42)),
    ]),
    "逻辑回归": Pipeline([
        ("pre", pre_lr),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   random_state=42)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ---------- 4. 评估（5 折交叉验证，阈值 0.5） ----------
rows, cms = [], {}
for name, pipe in models.items():
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    # 名额有限场景：按风险分值排序，复核前 20% 客户能覆盖多少违约客户
    k = int(round(len(y) * 0.2))
    top_idx = np.argsort(-proba)[:k]
    top_recall = y.iloc[top_idx].sum() / y.sum()

    rows.append({
        "模型": name,
        "准确率": accuracy_score(y, pred),
        "精确率": precision_score(y, pred, zero_division=0),
        "召回率": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, proba),
        "找到(TP)": tp, "漏掉(FN)": fn, "误报(FP)": fp, "正确排除(TN)": tn,
        "前20%复核覆盖": top_recall,
    })
    cms[name] = np.array([[tn, fp], [fn, tp]])

res = pd.DataFrame(rows).set_index("模型")
for c in ["准确率", "精确率", "召回率", "F1", "ROC-AUC", "前20%复核覆盖"]:
    res[c] = res[c].map(lambda v: round(v, 3))
for c in ["找到(TP)", "漏掉(FN)", "误报(FP)", "正确排除(TN)"]:
    res[c] = res[c].astype(int)

print("\n===== 指标对比（5 折交叉验证，阈值 0.5） =====")
print(res.to_string())

# 导出 CSV / Markdown
res.to_csv(os.path.join(OUT, "model_comparison.csv"), encoding="utf-8-sig")
with open(os.path.join(OUT, "model_comparison.md"), "w", encoding="utf-8") as f:
    f.write("教学演示虚构数据，非真实统计\n\n")
    f.write("| " + " | ".join(["模型"] + list(res.columns)) + " |\n|" +
            "|".join(["---"] * (len(res.columns) + 1)) + "|\n" +
            "\n".join("| " + " | ".join([idx] + [str(v) for v in r]) + " |"
                      for idx, r in zip(res.index, res.values)))
    f.write("\n\n> 注：找到=TP，漏掉=FN，误报=FP；前20%复核覆盖=按风险分排序复核40人可覆盖的违约客户比例。\n")

# ---------- 5. 混淆矩阵图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
labels = np.array([["正确排除\n(TN)", "误报\n(FP)"], ["漏掉\n(FN)", "找到\n(TP)"]])
for ax, (name, cm) in zip(axes, cms.items()):
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.25)
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax.text(j, i, f"{labels[i, j]}\n{v} 人", ha="center", va="center",
                    fontsize=12,
                    color="white" if v > cm.max() * 0.55 else "#1f2937")
    ax.set_xticks([0, 1], ["预测正常", "预测违约"])
    ax.set_yticks([0, 1], ["实际正常", "实际违约"])
    ax.set_title(f"{name}（5 折交叉验证，阈值 0.5）", fontsize=12)
    ax.set_xlabel("模型判断")
    ax.set_ylabel("真实情况")

fig.suptitle("违约识别混淆矩阵对比", fontsize=15, fontweight="bold")
fig.text(0.5, 0.005, "教学演示虚构数据，非真实统计", ha="center",
         fontsize=9, color="gray")
fig.tight_layout(rect=[0, 0.04, 1, 0.94])
fig.savefig(os.path.join(OUT, "confusion_matrices.png"), dpi=200)
print("\n图已保存:", os.path.join(OUT, "confusion_matrices.png"))

# ---------- 6. 决策树可解释性：特征重要性与规则 ----------
tree_pipe = models["决策树"].fit(X, y)
feature_names = tree_pipe.named_steps["pre"].get_feature_names_out()


def clean_name(n):
    if n.startswith("num__"):
        return n[len("num__"):]
    if n.startswith("cat__"):
        body = n[len("cat__"):]
        for c in cat_cols:
            if body.startswith(c + "_"):
                return f"{c}={body[len(c) + 1:]}"
        return body
    return n


cn_names = [clean_name(n) for n in feature_names]
imp = pd.Series(tree_pipe.named_steps["clf"].feature_importances_, index=cn_names)
imp = imp.sort_values(ascending=False)
imp.name = "importance"
imp.to_csv(os.path.join(OUT, "feature_importance.csv"), encoding="utf-8-sig")
print("\n===== 决策树特征重要性（Top 8） =====")
print(imp.head(8).round(3).to_string())

top = imp[imp > 0].head(10).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.barh(top.index, top.values, color="#2f6fb3")
ax.set_xlabel("特征重要性（不纯度下降占比）")
ax.set_title("决策树特征重要性 Top 10", fontsize=13, fontweight="bold")
for y_pos, v in enumerate(top.values):
    ax.text(v + 0.005, y_pos, f"{v:.3f}", va="center", fontsize=9, color="#1f2937")
ax.set_xlim(0, max(top.values) * 1.18)
fig.text(0.5, 0.01, "教学演示虚构数据，非真实统计", ha="center", fontsize=9, color="gray")
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(os.path.join(OUT, "feature_importance.png"), dpi=200)
plt.close(fig)

from sklearn.tree import export_text
rules = export_text(tree_pipe.named_steps["clf"], feature_names=cn_names)
with open(os.path.join(OUT, "decision_rules.txt"), "w", encoding="utf-8") as f:
    f.write("教学演示虚构数据，非真实统计\n\n")
    f.write("决策树规则（max_depth=4, min_samples_leaf=5，全量 200 条训练，仅用于解释）\n\n")
    f.write(rules)
print("图已保存:", os.path.join(OUT, "feature_importance.png"))
