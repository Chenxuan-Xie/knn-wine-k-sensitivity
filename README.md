# KNN k-Value Sensitivity Analysis on Wine Dataset

本仓库包含一项关于 **k-Nearest Neighbors (KNN)** 算法中邻域大小 \(k\) 取值敏感性的实验研究，实验对象为经典的 **Wine 数据集**。

## 项目简介

本项目系统分析了不同 \(k\) 值对 KNN 分类性能的影响，并重点比较了：

- 不同距离度量（Euclidean / Manhattan）
- 不同 \(k\) 取值下的性能变化趋势
- 特征归一化对 KNN 分类结果的影响

实验结果用于支撑论文中的实验结论，强调 KNN 超参数选择与数据预处理的重要性。

## 文件说明

- `KNN_Wine_Experiment.py`  
  主实验代码，包含数据加载、模型训练、性能评估与可视化。

- `k_sensitivity.pdf`  
  不同 \(k\) 值下 KNN 性能变化曲线。

- `distance_compare.pdf`  
  Euclidean 与 Manhattan 距离下性能对比结果。

- `confusion_matrix.pdf`  
  最优模型对应的混淆矩阵可视化结果。

## 运行方式

1. 安装依赖：
   ```bash
   pip install -r requirements.txt

2. 运行实验代码：
    ```bash
   python KNN_Wine_Experiment.py
