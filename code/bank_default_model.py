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
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (StratifiedKFold, RepeatedStratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             brier_score_loss)

# ---------- 路径 ----------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "bank_customers.csv")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

# ---------- 中文字体 ----------
rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
rcParams["axes.unicode_minus"] = False
SEED = 42

# ---------- 1. 读取与目标列 ----------
df = pd.read_csv(DATA)
TARGET = "is_default"
DROP = ["customer_id", "risk_level"]          # 编号无意义；risk_level 直接泄露答案

y = df[TARGET].astype(int)
X = df.drop(columns=DROP + [TARGET])

num_cols = ["age", "account_age_months", "product_count", "balance",
            "avg_monthly_spend", "loan_flag", "overdue_count"]
cat_cols = ["gender", "city"]
SKEW_COLS = ["balance", "avg_monthly_spend"]

print("样本数:", len(df), "| 违约客户:", int(y.sum()),
      "| 违约率: {:.1%}".format(y.mean()))
print("缺失值:\n", df[num_cols + cat_cols].isna().sum()[lambda s: s > 0].to_string())

# ---------- 2. 预处理与模型 ----------
def build_model(kind, cats=("gender", "city"), log_skew=False):
    """kind: 'tree' 或 'lr'；cats 为参与建模的类别列；log_skew 仅用于逻辑回归"""
    parts = []
    if kind == "tree":
        parts.append(("num", SimpleImputer(strategy="median"), num_cols))
    elif log_skew:
        other = [c for c in num_cols if c not in SKEW_COLS]
        parts.append(("num_skew", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("sc", StandardScaler()),
        ]), SKEW_COLS))
        parts.append(("num_other", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), other))
    else:
        parts.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num_cols))
    if len(cats) > 0:
        parts.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), list(cats)))
    pre = ColumnTransformer(parts)
    if kind == "tree":
        clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                     class_weight="balanced",
                                     random_state=SEED)
    else:
        clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                                 random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def clean_name(n):
    if n.startswith("num__"):
        return n[len("num__"):]
    if n.startswith("num_skew__"):
        return n[len("num_skew__"):]
    if n.startswith("num_other__"):
        return n[len("num_other__"):]
    if n.startswith("cat__"):
        body = n[len("cat__"):]
        for c in cat_cols:
            if body.startswith(c + "_"):
                return f"{c}={body[len(c) + 1:]}"
        return body
    return n


models = {
    "决策树": build_model("tree"),
    "逻辑回归": build_model("lr"),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def oof_eval(pipe, X_, y_, cv_):
    """返回 OOF 概率与阈值 0.5 下的指标字典"""
    proba = cross_val_predict(pipe, X_, y_, cv=cv_, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_, pred, labels=[0, 1]).ravel()
    return proba, pred, {
        "准确率": accuracy_score(y_, pred),
        "精确率": precision_score(y_, pred, zero_division=0),
        "召回率": recall_score(y_, pred),
        "F1": f1_score(y_, pred),
        "ROC-AUC": roc_auc_score(y_, proba),
        "找到(TP)": int(tp), "漏掉(FN)": int(fn),
        "误报(FP)": int(fp), "正确排除(TN)": int(tn),
    }


# ---------- 3. 主评估：5 折分层交叉验证 ----------
rows, cms, probas, preds = [], {}, {}, {}
for name, pipe in models.items():
    proba, pred, m = oof_eval(pipe, X, y, cv)
    probas[name], preds[name] = proba, pred
    k = int(round(len(y) * 0.2))
    top_idx = np.argsort(-proba)[:k]
    m["前20%复核覆盖"] = y.iloc[top_idx].sum() / y.sum()
    rows.append({"模型": name, **m})
    cms[name] = np.array([[m["正确排除(TN)"], m["误报(FP)"]], [m["漏掉(FN)"], m["找到(TP)"]]])

res = pd.DataFrame(rows).set_index("模型")
for c in ["准确率", "精确率", "召回率", "F1", "ROC-AUC", "前20%复核覆盖"]:
    res[c] = res[c].map(lambda v: round(v, 3))

print("\n===== 指标对比（5 折交叉验证，阈值 0.5） =====")
print(res.to_string())

res.to_csv(os.path.join(OUT, "model_comparison.csv"), encoding="utf-8-sig")
with open(os.path.join(OUT, "model_comparison.md"), "w", encoding="utf-8") as f:
    f.write("教学演示虚构数据，非真实统计\n\n")
    f.write("| " + " | ".join(["模型"] + list(res.columns)) + " |\n|" +
            "|".join(["---"] * (len(res.columns) + 1)) + "|\n" +
            "\n".join("| " + " | ".join([idx] + [str(v) for v in r]) + " |"
                      for idx, r in zip(res.index, res.values)))
    f.write("\n\n> 注：找到=TP，漏掉=FN，误报=FP；前20%复核覆盖=按风险分排序复核40人可覆盖的违约客户比例。\n")

# ---------- 4. 混淆矩阵图 ----------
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
plt.close(fig)

# ---------- 5. 决策树可解释性：特征重要性与规则 ----------
tree_pipe = build_model("tree").fit(X, y)
feature_names = [clean_name(n) for n in tree_pipe.named_steps["pre"].get_feature_names_out()]
imp = pd.Series(tree_pipe.named_steps["clf"].feature_importances_, index=feature_names)
imp = imp.sort_values(ascending=False)
imp.name = "importance"
imp.to_csv(os.path.join(OUT, "feature_importance.csv"), encoding="utf-8-sig")
print("\n===== 决策树特征重要性（Top 8） =====")
print(imp.head(8).round(3).to_string())

top = imp[imp.round(3) > 0].head(10).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.barh(top.index, top.values, color="#2f6fb3")
ax.set_xlabel("特征重要性（不纯度下降占比）")
ax.set_title("决策树特征重要性（非零特征）", fontsize=13, fontweight="bold")
for y_pos, v in enumerate(top.values):
    ax.text(v + 0.005, y_pos, f"{v:.3f}", va="center", fontsize=9, color="#1f2937")
ax.set_xlim(0, max(top.values) * 1.18)
fig.text(0.5, 0.01, "教学演示虚构数据，非真实统计", ha="center", fontsize=9, color="gray")
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(os.path.join(OUT, "feature_importance.png"), dpi=200)
plt.close(fig)

rules = export_text(tree_pipe.named_steps["clf"], feature_names=feature_names)
with open(os.path.join(OUT, "decision_rules.txt"), "w", encoding="utf-8") as f:
    f.write("教学演示虚构数据，非真实统计\n\n")
    f.write("决策树规则（max_depth=4, min_samples_leaf=5，全量 200 条训练，仅用于解释）\n\n")
    f.write(rules)

# ---------- 6. 逻辑回归标准化系数 ----------
logit_pipe = build_model("lr").fit(X, y)
coef_names = [clean_name(n) for n in logit_pipe.named_steps["pre"].get_feature_names_out()]
coefs = logit_pipe.named_steps["clf"].coef_[0]
coef_df = pd.DataFrame({
    "特征": coef_names,
    "标准化系数": np.round(coefs, 3),
    "OR": np.round(np.exp(coefs), 3),
    "方向": np.where(coefs > 0, "推高违约风险", "降低违约风险"),
})
coef_df = coef_df.reindex(coef_df["标准化系数"].abs().sort_values(ascending=False).index)
coef_df.to_csv(os.path.join(OUT, "logit_coefficients.csv"), index=False, encoding="utf-8-sig")
print("\n===== 逻辑回归标准化系数（按绝对值排序，Top 6） =====")
print(coef_df.head(6).to_string(index=False))

# ---------- 7. 逾期次数分组违约率（业务规律） ----------
ov = df.copy()
ov["逾期次数分组"] = np.where(ov["overdue_count"] >= 3, "≥3", ov["overdue_count"].astype(str))
ov_order = ["0", "1", "2", "≥3"]
ov_g = ov.groupby("逾期次数分组")["is_default"].agg(["count", "sum", "mean"]).reindex(ov_order)
ov_g.columns = ["人数", "违约人数", "违约率"]
ov_g["违约率"] = ov_g["违约率"].round(3)
ov_g.to_csv(os.path.join(OUT, "overdue_default_rate.csv"), encoding="utf-8-sig")
print("\n===== 逾期次数分组违约率 =====")
print(ov_g.to_string())

fig, ax = plt.subplots(figsize=(7.4, 4.2))
colors = ["#9cc3e5", "#6aa2d8", "#e08a4a", "#c0392b"]
bars = ax.bar(ov_g.index, ov_g["违约率"] * 100, color=colors, width=0.58)
for b, (idx, r) in zip(bars, ov_g.iterrows()):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
            f"{r['违约率'] * 100:.1f}%\n({int(r['违约人数'])}/{int(r['人数'])} 人)",
            ha="center", va="bottom", fontsize=9, color="#1f2937")
ax.set_ylim(0, 118)
ax.set_xlabel("逾期次数（次）")
ax.set_ylabel("违约率（%）")
ax.set_title("不同逾期次数客户的违约率", fontsize=13, fontweight="bold")
fig.text(0.5, 0.01, "教学演示虚构数据，非真实统计", ha="center", fontsize=9, color="gray")
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(os.path.join(OUT, "overdue_default_rate.png"), dpi=200)
plt.close(fig)

# ---------- 8. 复核名额权衡（含随机基线）与成本敏感性 ----------
quota_rows = []
for k in [20, 40, 60]:
    qrow = {"复核名额": k, "随机_期望找到": round(k * y.mean(), 1),
            "随机_期望覆盖率": round(k / len(y), 3)}
    for name, proba in probas.items():
        found = int(y.iloc[np.argsort(-proba)[:k]].sum())
        qrow[f"{name}_找到"] = found
        qrow[f"{name}_漏掉"] = int(y.sum() - found)
        qrow[f"{name}_误报"] = k - found
        qrow[f"{name}_覆盖率"] = round(found / y.sum(), 3)
    quota_rows.append(qrow)
quota_df = pd.DataFrame(quota_rows)
quota_df.to_csv(os.path.join(OUT, "quota_table.csv"), index=False, encoding="utf-8-sig")
print("\n===== 不同复核名额下的结果 =====")
print(quota_df.to_string(index=False))

ks = np.arange(1, len(y) + 1)
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
colors_m = {"决策树": "#e08a4a", "逻辑回归": "#2f6fb3"}
for name, proba in probas.items():
    order = np.argsort(-proba)
    cum = np.cumsum(y.iloc[order].to_numpy())
    axes[0].plot(ks, cum, label=name, color=colors_m[name], linewidth=2)
    axes[1].plot(ks, ks - cum, label=name, color=colors_m[name], linewidth=2)
axes[0].plot(ks, ks * y.mean(), "--", color="#7f8c8d", label="随机复核（期望）")
axes[0].axvline(40, color="#95a5a6", linestyle=":", linewidth=1.2)
axes[0].scatter([40], [y.iloc[np.argsort(-probas["逻辑回归"])[:40]].sum()], color="#2f6fb3", zorder=5)
axes[0].scatter([40], [y.iloc[np.argsort(-probas["决策树"])[:40]].sum()], color="#e08a4a", zorder=5)
axes[0].set_xlabel("复核人数（按风险分从高到低）")
axes[0].set_ylabel("找到的违约客户数")
axes[0].set_title("复核名额与覆盖违约客户数")
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.25)
axes[1].axvline(40, color="#95a5a6", linestyle=":", linewidth=1.2)
axes[1].set_xlabel("复核人数（按风险分从高到低）")
axes[1].set_ylabel("误报人数（正常客户被复核）")
axes[1].set_title("复核名额与误报人数")
axes[1].legend(fontsize=8.5)
axes[1].grid(alpha=0.25)
fig.suptitle("复核名额权衡：模型 vs 随机基线（5 折交叉验证样本外概率）", fontsize=14, fontweight="bold")
fig.text(0.5, 0.005, "教学演示虚构数据，非真实统计", ha="center", fontsize=9, color="gray")
fig.tight_layout(rect=[0, 0.04, 1, 0.93])
fig.savefig(os.path.join(OUT, "quota_curve.png"), dpi=200)
plt.close(fig)


def best_threshold(proba, y_true, ratio):
    """ratio = 漏掉1个违约的损失 / 复核1人的成本；成本 = ratio*FN + FP"""
    cand = np.unique(np.round(np.concatenate([[0.0], proba, [1.0001]]), 6))
    best = None
    for t in cand:
        pred = (proba >= t).astype(int)
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        cost = ratio * fn + fp
        key = (cost, abs(t - 0.5))
        if best is None or key < best[0]:
            best = (key, t, int(pred.sum()), int(y_true.sum() - fn), fn, fp, cost)
    _, t, n_rev, tp, fn, fp, cost = best
    return t, n_rev, tp, fn, fp, cost


cost_rows = []
for ratio in [1, 2, 5, 10, 20]:
    for name, proba in probas.items():
        t, n_rev, tp, fn, fp, cost = best_threshold(proba, y.to_numpy(), ratio)
        cost_rows.append({
            "模型": name, "漏报成本倍数(L/C)": ratio, "最优阈值": round(float(t), 3),
            "复核人数": n_rev, "找到(TP)": tp, "漏掉(FN)": fn, "误报(FP)": fp,
            "总成本(复核1人=1)": cost,
        })
cost_df = pd.DataFrame(cost_rows)
cost_df.to_csv(os.path.join(OUT, "cost_sensitivity.csv"), index=False, encoding="utf-8-sig")
print("\n===== 成本敏感性：不同 L/C 下的最优阈值 =====")
print(cost_df.to_string(index=False))

# ---------- 9. 稳定性：重复 10x5 折 + OOF bootstrap 95% CI ----------
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
scoring = {"准确率": "accuracy", "精确率": "precision", "召回率": "recall",
           "F1": "f1", "ROC-AUC": "roc_auc"}
rep_scores = {}
for name, pipe in models.items():
    sc = cross_validate(pipe, X, y, cv=rskf, scoring=scoring)
    rep_scores[name] = {m: (sc["test_" + m].mean(), sc["test_" + m].std()) for m in scoring}
print("\n===== 重复 10x5 折（均值±标准差） =====")
for name, d in rep_scores.items():
    print(name, "|", " | ".join(f"{m} {v[0]:.3f}±{v[1]:.3f}" for m, v in d.items()))


def bootstrap_ci(y_true, pred, proba, metric, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y_true)
    p_arr, pr_arr = np.asarray(pred), np.asarray(proba)
    n = len(y_arr)
    vals = []
    while len(vals) < n_boot:
        idx = rng.integers(0, n, n)
        yb = y_arr[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        if metric == "召回率":
            vals.append(recall_score(yb, p_arr[idx], zero_division=0))
        elif metric == "精确率":
            vals.append(precision_score(yb, p_arr[idx], zero_division=0))
        elif metric == "F1":
            vals.append(f1_score(yb, p_arr[idx], zero_division=0))
        else:
            vals.append(roc_auc_score(yb, pr_arr[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


stab_rows = []
for name in models:
    for metric in ["召回率", "精确率", "F1", "ROC-AUC"]:
        lo, hi = bootstrap_ci(y, preds[name], probas[name], metric)
        mean_r, std_r = rep_scores[name][metric]
        stab_rows.append({
            "模型": name, "指标": metric,
            "重复CV均值": round(mean_r, 3), "重复CV标准差": round(std_r, 3),
            "OOF值": round(float(res.loc[name, metric]), 3),
            "bootstrap95%CI下限": round(lo, 3), "bootstrap95%CI上限": round(hi, 3),
        })
stab_df = pd.DataFrame(stab_rows)
stab_df.to_csv(os.path.join(OUT, "stability.csv"), index=False, encoding="utf-8-sig")


def paired_diff_ci(y_true, pred_a, proba_a, pred_b, proba_b, metric,
                   n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y_true)
    pa, pb = np.asarray(pred_a), np.asarray(pred_b)
    pra, prb = np.asarray(proba_a), np.asarray(proba_b)
    n = len(y_arr)
    vals = []
    while len(vals) < n_boot:
        idx = rng.integers(0, n, n)
        yb = y_arr[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        if metric == "召回率":
            va = recall_score(yb, pa[idx], zero_division=0)
            vb = recall_score(yb, pb[idx], zero_division=0)
        elif metric == "精确率":
            va = precision_score(yb, pa[idx], zero_division=0)
            vb = precision_score(yb, pb[idx], zero_division=0)
        elif metric == "F1":
            va = f1_score(yb, pa[idx], zero_division=0)
            vb = f1_score(yb, pb[idx], zero_division=0)
        else:
            va = roc_auc_score(yb, pra[idx])
            vb = roc_auc_score(yb, prb[idx])
        vals.append(va - vb)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi), float(np.mean(vals))


diff_rows = []
for metric in ["召回率", "精确率", "F1", "ROC-AUC"]:
    lo, hi, mean_d = paired_diff_ci(y, preds["逻辑回归"], probas["逻辑回归"],
                                    preds["决策树"], probas["决策树"], metric)
    diff_rows.append({
        "指标": metric,
        "差值(逻辑回归-决策树)": round(float(res.loc["逻辑回归", metric] - res.loc["决策树", metric]), 3),
        "bootstrap均值": round(mean_d, 3),
        "95%CI下限": round(lo, 3), "95%CI上限": round(hi, 3),
        "差值是否显著(CI不跨0)": "是" if (lo > 0 or hi < 0) else "否",
    })
diff_df = pd.DataFrame(diff_rows)
diff_df.to_csv(os.path.join(OUT, "paired_diff_ci.csv"), index=False, encoding="utf-8-sig")
print("\n===== 稳定性与配对差异 95% CI =====")
print(stab_df.to_string(index=False))
print(diff_df.to_string(index=False))

# ---------- 10. 概率校准（sigmoid） ----------
cal_rows = []
cal_probas = {}
for name, pipe in models.items():
    proba = probas[name]
    cal_rows.append({
        "模型": name, "方案": "校准前",
        "平均预测违约概率": round(float(proba.mean()), 3),
        "实际违约率": round(float(y.mean()), 3),
        "Brier分数": round(float(brier_score_loss(y, proba)), 3),
        "ROC-AUC": round(float(roc_auc_score(y, proba)), 3),
    })
    cal_pipe = CalibratedClassifierCV(pipe, method="sigmoid",
                                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    pc = cross_val_predict(cal_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    cal_probas[name] = pc
    cal_rows.append({
        "模型": name, "方案": "sigmoid校准后",
        "平均预测违约概率": round(float(pc.mean()), 3),
        "实际违约率": round(float(y.mean()), 3),
        "Brier分数": round(float(brier_score_loss(y, pc)), 3),
        "ROC-AUC": round(float(roc_auc_score(y, pc)), 3),
    })
cal_df = pd.DataFrame(cal_rows)
cal_df.to_csv(os.path.join(OUT, "calibration.csv"), index=False, encoding="utf-8-sig")
print("\n===== 概率校准对比 =====")
print(cal_df.to_string(index=False))

# ---------- 11. 预处理与合规敏感性 ----------
sens_rows = []
# 主方案
for name in ["决策树", "逻辑回归"]:
    m = oof_eval(models[name], X, y, cv)[2]
    sens_rows.append({"方案": "主方案（5折CV）", "模型": name, **{k: round(m[k], 3) if k not in
                    ["找到(TP)", "漏掉(FN)", "误报(FP)"] else m[k] for k in
                    ["准确率", "精确率", "召回率", "F1", "ROC-AUC", "找到(TP)", "漏掉(FN)", "误报(FP)"]}})
# 删除含缺失的样本
mask = df[["age", "city"]].notna().all(axis=1)
X_dm, y_dm = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
cv_dm = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for name, kind in [("决策树", "tree"), ("逻辑回归", "lr")]:
    m = oof_eval(build_model(kind), X_dm, y_dm, cv_dm)[2]
    sens_rows.append({"方案": f"删除缺失行（n={int(mask.sum())}）", "模型": name,
                      **{k: round(m[k], 3) if k not in ["找到(TP)", "漏掉(FN)", "误报(FP)"]
                         else m[k] for k in ["准确率", "精确率", "召回率", "F1", "ROC-AUC",
                                             "找到(TP)", "漏掉(FN)", "误报(FP)"]}})
# 逻辑回归对偏态特征做 log 变换
m = oof_eval(build_model("lr", log_skew=True), X, y, cv)[2]
sens_rows.append({"方案": "主方案：LR加log变换", "模型": "逻辑回归",
                  **{k: round(m[k], 3) if k not in ["找到(TP)", "漏掉(FN)", "误报(FP)"]
                     else m[k] for k in ["准确率", "精确率", "召回率", "F1", "ROC-AUC",
                                         "找到(TP)", "漏掉(FN)", "误报(FP)"]}})
# 去掉敏感属性 gender、city
X_ns = X.drop(columns=["gender", "city"])
for name, kind in [("决策树", "tree"), ("逻辑回归", "lr")]:
    m = oof_eval(build_model(kind, cats=()), X_ns, y, cv)[2]
    sens_rows.append({"方案": "去掉性别与城市", "模型": name,
                      **{k: round(m[k], 3) if k not in ["找到(TP)", "漏掉(FN)", "误报(FP)"]
                         else m[k] for k in ["准确率", "精确率", "召回率", "F1", "ROC-AUC",
                                             "找到(TP)", "漏掉(FN)", "误报(FP)"]}})
sens_df = pd.DataFrame(sens_rows)
sens_df.to_csv(os.path.join(OUT, "sensitivity.csv"), index=False, encoding="utf-8-sig")
print("\n===== 预处理与合规敏感性 =====")
print(sens_df.to_string(index=False))

# 分组违约率（性别 / 城市）
grp_rows = []
for col in ["gender", "city"]:
    g = df.groupby(col)["is_default"].agg(["count", "sum", "mean"])
    for idx, r in g.iterrows():
        grp_rows.append({"分组字段": col, "取值": idx, "人数": int(r["count"]),
                         "违约人数": int(r["sum"]), "违约率": round(float(r["mean"]), 3)})
grp_df = pd.DataFrame(grp_rows)
grp_df.to_csv(os.path.join(OUT, "group_default_rate.csv"), index=False, encoding="utf-8-sig")
print("\n===== 性别/城市分组违约率 =====")
print(grp_df.to_string(index=False))

print("\n全部输出已保存到:", OUT)
