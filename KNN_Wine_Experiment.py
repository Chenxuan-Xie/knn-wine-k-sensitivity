# ===================== 模块1：导入所有需要的库 =====================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import MinMaxScaler  # 归一化

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# ===================== 模块2：加载并预处理数据 =====================
# 1. 加载葡萄酒数据集
wine = load_wine()
X = wine.data                       # 特征（13个）
y = wine.target                     # 标签（3类）
feature_names = wine.feature_names  # 特征名
target_names = wine.target_names    # 类别名

# 2. 打印数据集基本信息（论文Table 1）
print("===== 数据集基本信息 =====")
print(f"样本数量：{X.shape[0]}, 特征数量：{X.shape[1]}")
print(f"类别数量：{len(np.unique(y))}, 类别名：{target_names}")

# 3. 计算特征统计信息（均值±标准差，论文Table 1）
wine_df = pd.DataFrame(X, columns=feature_names)
wine_df['class'] = y
class_stats = wine_df.groupby('class').agg(['mean', 'std'])
print("\n===== 各特征的均值±标准差（按类别） =====")
print(class_stats.round(2))

# 4. 分层拆分训练集/测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y  # stratify=y：分层抽样
)
print(f"\n===== 数据集拆分 =====")
print(f"训练集样本数：{X_train.shape[0]}, 测试集样本数：{X_test.shape[0]}")

# 5. 保存原始特征
X_train_raw = X_train.copy()
X_test_raw = X_test.copy()

# 6. 特征归一化
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# ===================== 模块3：实验1：k值敏感性分析（欧氏距离） =====================
print("\n===== 实验1：k值敏感性分析（欧氏距离） =====")
# 1. 定义要测试的k值（1,3,5,7,9,11,13,15）
ks = [1, 3, 5, 7, 9, 11, 13, 15]
# 存储每个k值的评估指标
acc_list = []           # 准确率
macro_f1_list = []      # 宏F1
weighted_f1_list = []   # 加权F1

# 2. 遍历k值，训练KNN并计算指标
for k in ks:
    # 初始化KNN（欧氏距离）
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    # 训练模型
    knn.fit(X_train, y_train)
    # 预测测试集
    y_pred = knn.predict(X_test)
    # 计算指标
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')
    # 存储结果
    acc_list.append(acc)
    macro_f1_list.append(macro_f1)
    weighted_f1_list.append(weighted_f1)
    # 打印当前k值的结果
    print(f"k={k}：准确率={acc:.4f}, 宏F1={macro_f1:.4f}, 加权F1={weighted_f1:.4f}")

# 3. 生成论文图1：k值敏感性折线图（准确率+宏F1）
plt.figure(figsize=(10, 6))
plt.plot(ks, acc_list, marker='o', linewidth=2, label='Accuracy')
plt.plot(ks, macro_f1_list, marker='s', linewidth=2, label='Macro-F1')
plt.xlabel("k-Value (Number of Neighbors)")
plt.ylabel("Performance (%)")
plt.title("KNN Performance vs. k-Value (Euclidean Distance)")
plt.xticks(ks)
plt.ylim(0.9, 1.0)
plt.legend()
plt.tight_layout()
plt.savefig("k_sensitivity.pdf", dpi=300, bbox_inches='tight')
plt.close()
print("\n图1（k_sensitivity.pdf）已保存！")

# 4. 5折交叉验证（论文Table 3）
print("\n===== 5折交叉验证结果 =====")
cv_ks = [1, 5, 15]  # 选关键k值验证
cv_results = {}
for k in cv_ks:
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    # 分层5折交叉验证
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # 计算交叉验证准确率
    cv_acc = cross_val_score(knn, X_train, y_train, cv=skf, scoring='accuracy')
    cv_results[k] = {
        'mean_acc': cv_acc.mean(),
        'std_acc': cv_acc.std()
    }
    print(f"k={k}：交叉验证均值准确率={cv_acc.mean():.4f}, 标准差={cv_acc.std():.4f}")

# ===================== 模块4：实验2：距离度量对比（欧氏vs曼哈顿） =====================
print("\n===== 实验2：距离度量对比 =====")
# 1. 定义要测试的距离度量
metrics = {
    'euclidean': 'Euclidean Distance',
    'manhattan': 'Manhattan Distance'
}
# 存储不同距离的准确率
metric_acc = {metric: [] for metric in metrics.keys()}

# 2. 遍历距离度量和k值
for metric in metrics.keys():
    for k in ks:
        knn = KNeighborsClassifier(n_neighbors=k, metric=metric)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        metric_acc[metric].append(acc)
    # 打印当前距离的最优结果
    max_acc = max(metric_acc[metric])
    best_k = ks[metric_acc[metric].index(max_acc)]
    print(f"{metrics[metric]}：最优k={best_k}, 最高准确率={max_acc:.4f}")

# 3. 论文图2：距离度量对比折线图
plt.figure(figsize=(10, 6))
plt.plot(ks, metric_acc['euclidean'], marker='o', linewidth=2, label='Euclidean Distance')
plt.plot(ks, metric_acc['manhattan'], marker='s', linewidth=2, label='Manhattan Distance')
plt.xlabel("k-Value (Number of Neighbors)")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Comparison: Euclidean vs. Manhattan Distance")
plt.xticks(ks)
plt.ylim(0.88, 1.0)
plt.legend()
plt.tight_layout()
plt.savefig("distance_compare.pdf", dpi=300, bbox_inches='tight')
plt.close()
print("\n图2（distance_compare.pdf）已保存！")

# ===================== 模块5：实验3：归一化影响分析 =====================
print("\n===== 实验3：归一化影响分析 =====")
# 1. 对数据进行Min-Max归一化（缩放到0-1）
scaler = MinMaxScaler()
X_train_norm = scaler.fit_transform(X_train_raw)
X_test_norm = scaler.transform(X_test_raw)

# 2. 测试关键k值（1,5,15）在归一化前后的准确率
norm_ks = [1, 5, 15]
norm_results = {}
for k in norm_ks:
    # 未归一化
    knn_original = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn_original.fit(X_train_raw, y_train)
    acc_original = accuracy_score(y_test, knn_original.predict(X_test_raw))
    # 归一化
    knn_norm = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn_norm.fit(X_train_norm, y_train)
    acc_norm = accuracy_score(y_test, knn_norm.predict(X_test_norm))
    # 存储结果
    norm_results[k] = {
        'original': acc_original,
        'normalized': acc_norm,
        'change': acc_norm - acc_original
    }
    print(f"k={k}：未归一化准确率={acc_original:.4f}, 归一化准确率={acc_norm:.4f}, 变化={acc_norm - acc_original:.4f}")

# ===================== 模块6：生成混淆矩阵（k=13，欧氏距离） =====================
print("\n===== 生成混淆矩阵 =====")
# 1. 训练最优模型（k=13，欧氏距离）
best_knn = KNeighborsClassifier(n_neighbors=13, metric='euclidean')
best_knn.fit(X_train, y_train)
y_pred_best = best_knn.predict(X_test)

# 2. 计算混淆矩阵
cm = confusion_matrix(y_test, y_pred_best)
# 3. 绘制混淆矩阵（论文图3）
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=target_names,
    yticklabels=target_names
)
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.title("Confusion Matrix (k=13, Euclidean Distance)")
plt.tight_layout()
plt.savefig("confusion_matrix.pdf", dpi=300, bbox_inches='tight')
plt.close()
print("\n图3（confusion_matrix.pdf）已保存！")

# ===================== 模块7：输出所有表格数据 =====================
print("\n===== 论文表格数据汇总 =====")
# Table 2：k值敏感性结果
print("\nTable 2 数据：")
for i, k in enumerate(ks):
    print(f"k={k}：准确率={acc_list[i]:.2%}, 宏F1={macro_f1_list[i]:.2%}, 加权F1={weighted_f1_list[i]:.2%}")

# Table 3：交叉验证结果
print("\nTable 3 数据：")
for k in cv_ks:
    print(f"k={k}：均值准确率={cv_results[k]['mean_acc']:.2%}, 标准差={cv_results[k]['std_acc']:.2%}")

# Table 4：距离度量对比结果
print("\nTable 4 数据：")
for metric in metrics.keys():
    max_acc = max(metric_acc[metric])
    best_k = ks[metric_acc[metric].index(max_acc)]
    print(f"{metrics[metric]}：最优k={best_k}, 准确率={max_acc:.2%}, 宏F1={f1_score(y_test, KNeighborsClassifier(n_neighbors=best_k, metric=metric).fit(X_train, y_train).predict(X_test), average='macro'):.2%}")

# Table 5：归一化影响结果
print("\nTable 5 数据：")
for k in norm_ks:
    print(f"k={k}：未归一化={norm_results[k]['original']:.2%}, 归一化={norm_results[k]['normalized']:.2%}, 变化={norm_results[k]['change']:.2%}")

print("\n===== 所有实验完成！生成的文件：=====")
print("1. k_sensitivity.pdf（论文图1）")
print("2. distance_compare.pdf（论文图2）")
print("3. confusion_matrix.pdf（论文图3）")