# hw2-mining｜银行零售客户违约识别

人工智能程序设计与实践 · 大作业 HW2：数据挖掘完整流程。

> 教学演示虚构数据，非真实统计。

## 业务问题
银行零售部人工复核名额有限，需要决定是否用模型辅助安排复核名单，并把有限名额优先分配给最可能违约的客户。对比决策树与逻辑回归。

## 结论与建议
1. 推荐逻辑回归：按 0.5 阈值找到 25 人、漏 5 人、误报 14 人；若只复核风险分前 40 人，可覆盖 25/30（83.3%）。
2. 决策树找到 27 人但误报 24 人，可用于解释高风险原因（逾期次数最重要），不单独定名单。
3. 模型只做排序，最终名单人工定案，并按月用新样本校准阈值。

## 目录结构
```
hw2-mining/
├── code/
│   ├── bank_default_model.py      # 预处理 + 双模型 + 评估 + 出图 + 特征重要性
│   └── requirements.txt
├── data/
│   └── bank_customers.csv         # 教学演示虚构数据
├── outputs/
│   ├── confusion_matrices.png     # 图1 混淆矩阵对比
│   ├── feature_importance.png     # 图2 决策树特征重要性
│   ├── feature_importance.csv
│   ├── decision_rules.txt         # 决策树规则（解释用）
│   ├── model_comparison.csv
│   └── model_comparison.md
├── HW2报告_银行零售客户违约识别.docx
├── AI使用记录.md
├── 作答登记.txt
└── README.md
```

## 运行方式
```bash
pip install -r code/requirements.txt
python code/bank_default_model.py
```

## 主要结果（5 折交叉验证，阈值 0.5）
| 模型 | 准确率 | 精确率 | 召回率 | F1 | ROC-AUC | 找到(TP) | 漏掉(FN) | 误报(FP) |
|---|---|---|---|---|---|---|---|---|
| 决策树 | 0.865 | 0.529 | 0.900 | 0.667 | 0.914 | 27 | 3 | 24 |
| 逻辑回归 | 0.905 | 0.641 | 0.833 | 0.725 | 0.968 | 25 | 5 | 14 |

注：找到=TP，漏掉=FN，误报=FP；全部 200 名客户的样本外预测汇总。

## 仓库地址
https://github.com/07wen07-arch/hw2-mining
