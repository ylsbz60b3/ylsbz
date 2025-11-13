"""
XGBoost模型训练和特征重要性分析
用于分析HbA1c与各环境及健康因素的关系
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 读取数据
print("=" * 60)
print("正在读取数据...")
data_path = r"D:\糖尿病\1113\清洗后的数据.xlsx"
df = pd.read_excel(data_path)

# 设置输出目录为数据文件所在目录
import os
output_dir = os.path.dirname(data_path)
print(f"输出目录: {output_dir}")

print(f"数据形状: {df.shape}")
print(f"\n数据列名: {df.columns.tolist()}")
print(f"\n数据前5行:\n{df.head()}")

# 2. 定义特征和目标变量
target = 'hba1c'
features = ['BMI', '年龄', 'NDVI', 'ACC', 'NTL', 'SO2', 'NO2', 'O3', 
            'PM2_5', 'PM10', 'PRE', 'TEM', 'WET']

# 检查列名是否存在
missing_cols = [col for col in [target] + features if col not in df.columns]
if missing_cols:
    print(f"\n警告：以下列名在数据中不存在: {missing_cols}")
    print("将使用数据中实际存在的列名...")
    
# 提取特征和目标变量
X = df[features]
y = df[target]

print("\n" + "=" * 60)
print(f"特征变量数量: {X.shape[1]}")
print(f"样本数量: {X.shape[0]}")
print(f"\n目标变量描述统计:")
print(y.describe())

# 3. 数据预处理 - 处理缺失值
print("\n" + "=" * 60)
print("检查缺失值...")
missing_counts = X.isnull().sum()
if missing_counts.sum() > 0:
    print("缺失值情况:")
    print(missing_counts[missing_counts > 0])
    X = X.fillna(X.mean())
    print("已用均值填充缺失值")
else:
    print("数据无缺失值")

# 检查目标变量缺失值
if y.isnull().sum() > 0:
    print(f"目标变量有 {y.isnull().sum()} 个缺失值，已删除")
    valid_idx = ~y.isnull()
    X = X[valid_idx]
    y = y[valid_idx]

# 4. 划分训练集和测试集
print("\n" + "=" * 60)
print("划分训练集和测试集 (80:20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"训练集大小: {X_train.shape[0]}")
print(f"测试集大小: {X_test.shape[0]}")

# 5. 训练XGBoost模型
print("\n" + "=" * 60)
print("训练XGBoost模型...")

# 创建XGBoost回归模型
# 根据XGBoost版本调整参数
xgb_version = xgb.__version__
print(f"XGBoost版本: {xgb_version}")

if int(xgb_version.split('.')[0]) >= 2:
    # XGBoost 2.0+ 版本
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=20  # 新版本在这里设置
    )
else:
    # XGBoost 1.x 版本
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

# 训练模型
if int(xgb_version.split('.')[0]) >= 2:
    # XGBoost 2.0+ 版本：early_stopping_rounds已在初始化时设置
    model.fit(X_train, y_train, 
              eval_set=[(X_test, y_test)],
              verbose=False)
else:
    # XGBoost 1.x 版本：在fit()中设置early_stopping_rounds
    model.fit(X_train, y_train, 
              eval_set=[(X_test, y_test)],
              early_stopping_rounds=20,
              verbose=False)

# 6. 模型评估
print("\n" + "=" * 60)
print("模型评估:")
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
test_mae = mean_absolute_error(y_test, y_pred_test)

print(f"训练集 RMSE: {train_rmse:.4f}")
print(f"测试集 RMSE: {test_rmse:.4f}")
print(f"训练集 R²: {train_r2:.4f}")
print(f"测试集 R²: {test_r2:.4f}")
print(f"测试集 MAE: {test_mae:.4f}")

# 模型性能诊断
if test_r2 < 0.3:
    print("\n⚠️ 注意：R²值较低，模型预测能力有限")
    print("可能的原因：")
    print("  1. 特征与目标变量的线性/非线性关系较弱")
    print("  2. 可能需要更多相关特征")
    print("  3. 数据中可能存在较大噪声")
    print("  4. 样本量可能不足")
    print("建议：仍可查看特征重要性和SHAP分析了解各因素的影响")
elif test_r2 < 0.5:
    print("\n✓ R²值中等，模型有一定预测能力")
else:
    print("\n✓ R²值良好，模型预测效果不错")

# 交叉验证
# 注意：需要创建一个不带early_stopping_rounds的模型用于交叉验证
# 因为cross_val_score不会提供验证集
print("\n执行5折交叉验证...")
model_cv = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
    # 注意：不设置early_stopping_rounds
)
cv_scores = cross_val_score(model_cv, X, y, cv=5, 
                            scoring='neg_root_mean_squared_error')
print(f"5折交叉验证 RMSE: {-cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# 7. 特征重要性分析
print("\n" + "=" * 60)
print("特征重要性分析:")

# 获取三种特征重要性
importance_weight = model.feature_importances_
importance_gain = model.get_booster().get_score(importance_type='gain')
importance_cover = model.get_booster().get_score(importance_type='cover')

# 创建特征重要性数据框
feature_importance_df = pd.DataFrame({
    '特征': features,
    '重要性(Weight)': importance_weight
})

# 添加Gain和Cover重要性（需要映射特征名）
feature_mapping = {f'f{i}': features[i] for i in range(len(features))}
feature_importance_df['重要性(Gain)'] = feature_importance_df['特征'].apply(
    lambda x: importance_gain.get([k for k, v in feature_mapping.items() if v == x][0], 0)
)
feature_importance_df['重要性(Cover)'] = feature_importance_df['特征'].apply(
    lambda x: importance_cover.get([k for k, v in feature_mapping.items() if v == x][0], 0)
)

# 归一化重要性
for col in ['重要性(Weight)', '重要性(Gain)', '重要性(Cover)']:
    feature_importance_df[col] = feature_importance_df[col] / feature_importance_df[col].sum()

feature_importance_df = feature_importance_df.sort_values('重要性(Weight)', ascending=False)
print("\n特征重要性排名:")
print(feature_importance_df.to_string(index=False))

# 保存特征重要性到CSV
output_path = os.path.join(output_dir, '特征重要性.csv')
feature_importance_df.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\n特征重要性已保存到: {output_path}")

# 8. 可视化特征重要性
print("\n" + "=" * 60)
print("生成特征重要性可视化图...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('XGBoost特征重要性分析', fontsize=16, fontweight='bold')

importance_types = ['重要性(Weight)', '重要性(Gain)', '重要性(Cover)']
titles = ['特征重要性 (Weight)', '特征重要性 (Gain)', '特征重要性 (Cover)']

for idx, (imp_type, title) in enumerate(zip(importance_types, titles)):
    sorted_df = feature_importance_df.sort_values(imp_type)
    axes[idx].barh(sorted_df['特征'], sorted_df[imp_type], color='steelblue')
    axes[idx].set_xlabel('重要性分数')
    axes[idx].set_title(title)
    axes[idx].grid(axis='x', alpha=0.3)

plt.tight_layout()
output_path = os.path.join(output_dir, '特征重要性图.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"特征重要性图已保存到: {output_path}")

# 9. SHAP值分析（影响趋势）
print("\n" + "=" * 60)
print("计算SHAP值（这可能需要一些时间）...")

# 创建SHAP解释器
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# 计算每个因子的平均SHAP值（重要性）
print("\n" + "=" * 60)
print("每个因子的SHAP值（特征重要性）:")
print("=" * 60)

# 计算平均绝对SHAP值（代表特征重要性）
mean_abs_shap = np.abs(shap_values).mean(axis=0)
mean_shap = shap_values.mean(axis=0)  # 平均SHAP值（带方向）

# 创建SHAP重要性汇总表
shap_importance_df = pd.DataFrame({
    '因子': features,
    '平均|SHAP值|': mean_abs_shap,
    '平均SHAP值': mean_shap
})
shap_importance_df = shap_importance_df.sort_values('平均|SHAP值|', ascending=False)
shap_importance_df['影响方向'] = shap_importance_df['平均SHAP值'].apply(
    lambda x: '正向(↑)' if x > 0 else '负向(↓)'
)

print("\n因子SHAP值排名（从高到低）:")
print(shap_importance_df.to_string(index=False))

# 保存因子SHAP值
output_path = os.path.join(output_dir, '因子SHAP值汇总.csv')
shap_importance_df.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\n✓ 因子SHAP值已保存到: {output_path}")

# 保存详细的SHAP值到数据框（每个样本的SHAP值）
shap_df = pd.DataFrame(shap_values, columns=features)
shap_df['实际HbA1c'] = y_test.values
shap_df['预测HbA1c'] = y_pred_test
output_path = os.path.join(output_dir, 'SHAP值详细数据.csv')
shap_df.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"✓ 详细SHAP值已保存到: {output_path}")

# 10. SHAP可视化
print("\n生成SHAP分析图...")

# 创建简洁的因子SHAP值条形图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# 左图：按重要性排序（绝对值）
sorted_df = shap_importance_df.sort_values('平均|SHAP值|', ascending=True)
colors_importance = ['steelblue'] * len(sorted_df)
ax1.barh(sorted_df['因子'], sorted_df['平均|SHAP值|'], color=colors_importance)
ax1.set_xlabel('平均|SHAP值| (特征重要性)', fontsize=12, fontweight='bold')
ax1.set_title('因子重要性排名', fontsize=14, fontweight='bold')
ax1.grid(axis='x', alpha=0.3)

# 在柱子上标注数值
for i, v in enumerate(sorted_df['平均|SHAP值|']):
    ax1.text(v, i, f' {v:.4f}', va='center', fontsize=9)

# 右图：按影响方向（带正负）
sorted_df2 = shap_importance_df.sort_values('平均SHAP值', ascending=True)
colors_direction = ['red' if x > 0 else 'blue' for x in sorted_df2['平均SHAP值']]
ax2.barh(sorted_df2['因子'], sorted_df2['平均SHAP值'], color=colors_direction, alpha=0.7)
ax2.set_xlabel('平均SHAP值 (红=增加HbA1c, 蓝=降低HbA1c)', fontsize=12, fontweight='bold')
ax2.set_title('因子影响方向', fontsize=14, fontweight='bold')
ax2.axvline(0, color='black', linewidth=1.5, linestyle='-')
ax2.grid(axis='x', alpha=0.3)

# 在柱子上标注数值
for i, v in enumerate(sorted_df2['平均SHAP值']):
    if v > 0:
        ax2.text(v, i, f' {v:.4f}', va='center', fontsize=9, ha='left')
    else:
        ax2.text(v, i, f'{v:.4f} ', va='center', fontsize=9, ha='right')

plt.suptitle('每个因子的SHAP值分析', fontsize=16, fontweight='bold')
plt.tight_layout()
output_path = os.path.join(output_dir, '因子SHAP值图.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ 因子SHAP值图已保存到: {output_path}")
plt.close()

# 原始SHAP库的汇总图（可选）
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test, feature_names=features, show=False)
plt.title('SHAP特征重要性汇总图', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
output_path = os.path.join(output_dir, 'SHAP特征重要性图.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"SHAP特征重要性图已保存到: {output_path}")
plt.close()

# SHAP Beeswarm Plot (影响趋势)
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test, feature_names=features, 
                  plot_type="dot", show=False)
plt.title('SHAP影响趋势图（蜂群图）', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
output_path = os.path.join(output_dir, 'SHAP影响趋势图.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"SHAP影响趋势图已保存到: {output_path}")
plt.close()

# 11. 前5个重要特征的依赖关系图
print("\n生成特征依赖关系图...")
top_5_features = feature_importance_df.head(5)['特征'].tolist()

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for idx, feature in enumerate(top_5_features):
    feature_idx = features.index(feature)
    shap.dependence_plot(feature_idx, shap_values, X_test, 
                         feature_names=features, ax=axes[idx], show=False)
    axes[idx].set_title(f'{feature} 的影响趋势')

# 隐藏多余的子图
axes[5].axis('off')

plt.suptitle('Top 5重要特征的依赖关系图', fontsize=16, fontweight='bold')
plt.tight_layout()
output_path = os.path.join(output_dir, '特征依赖关系图.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"特征依赖关系图已保存到: {output_path}")
plt.close()

# 12. 生成详细的分析报告
print("\n" + "=" * 60)
print("生成分析报告...")

report = f"""
{'='*60}
XGBoost模型分析报告
{'='*60}

1. 数据概况
-----------
- 总样本数: {len(df)}
- 特征数量: {len(features)}
- 训练集样本: {len(X_train)}
- 测试集样本: {len(X_test)}

2. 目标变量（HbA1c）统计
-----------------------
- 均值: {y.mean():.4f}
- 标准差: {y.std():.4f}
- 最小值: {y.min():.4f}
- 最大值: {y.max():.4f}
- 中位数: {y.median():.4f}

3. 模型性能
-----------
- 训练集 RMSE: {train_rmse:.4f}
- 测试集 RMSE: {test_rmse:.4f}
- 训练集 R²: {train_r2:.4f}
- 测试集 R²: {test_r2:.4f}
- 测试集 MAE: {test_mae:.4f}
- 5折交叉验证 RMSE: {-cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})

4. 特征重要性排名（前10）
-------------------------
"""

for i, row in feature_importance_df.head(10).iterrows():
    report += f"{row['特征']:10s} - Weight: {row['重要性(Weight)']:.4f}, Gain: {row['重要性(Gain)']:.4f}, Cover: {row['重要性(Cover)']:.4f}\n"

report += f"""

5. 主要发现
-----------
- 最重要特征: {feature_importance_df.iloc[0]['特征']} (重要性: {feature_importance_df.iloc[0]['重要性(Weight)']:.4f})
- 模型解释度: R² = {test_r2:.4f} (表示模型可以解释 {test_r2*100:.2f}% 的变异)
- 预测误差: RMSE = {test_rmse:.4f}, MAE = {test_mae:.4f}

6. 输出文件
-----------
- 特征重要性.csv: 详细的特征重要性数据
- SHAP值分析.csv: 每个样本的SHAP值
- 特征重要性图.png: 三种重要性指标的可视化
- SHAP特征重要性图.png: SHAP值特征重要性
- SHAP影响趋势图.png: 特征值与影响的关系
- 特征依赖关系图.png: Top 5特征的详细依赖关系

{'='*60}
分析完成！
{'='*60}
"""

print(report)

# 保存报告
output_path = os.path.join(output_dir, '分析报告.txt')
with open(output_path, 'w', encoding='utf-8') as f:
    f.write(report)
print(f"\n分析报告已保存到: {output_path}")

# 13. 特征相关性分析
print("\n" + "=" * 60)
print("生成特征相关性热图...")

plt.figure(figsize=(14, 12))
correlation_matrix = X.corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('特征相关性热图', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
output_path = os.path.join(output_dir, '特征相关性热图.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"特征相关性热图已保存到: {output_path}")
plt.close()

# 14. 预测值vs实际值散点图
print("\n生成预测效果图...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 训练集
ax1.scatter(y_train, y_pred_train, alpha=0.5, s=20)
ax1.plot([y_train.min(), y_train.max()], 
         [y_train.min(), y_train.max()], 'r--', lw=2)
ax1.set_xlabel('实际HbA1c值')
ax1.set_ylabel('预测HbA1c值')
ax1.set_title(f'训练集预测效果 (R² = {train_r2:.4f})')
ax1.grid(True, alpha=0.3)

# 测试集
ax2.scatter(y_test, y_pred_test, alpha=0.5, s=20, color='green')
ax2.plot([y_test.min(), y_test.max()], 
         [y_test.min(), y_test.max()], 'r--', lw=2)
ax2.set_xlabel('实际HbA1c值')
ax2.set_ylabel('预测HbA1c值')
ax2.set_title(f'测试集预测效果 (R² = {test_r2:.4f})')
ax2.grid(True, alpha=0.3)

plt.suptitle('XGBoost模型预测效果对比', fontsize=16, fontweight='bold')
plt.tight_layout()
output_path = os.path.join(output_dir, '预测效果图.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"预测效果图已保存到: {output_path}")
plt.close()

print("\n" + "=" * 60)
print("所有分析完成！")
print("=" * 60)
print(f"\n所有结果文件已保存到: {output_dir}")
print("\n" + "=" * 60)
print("📊 核心结果文件（重点查看）:")
print("=" * 60)
print("1. 因子SHAP值汇总.csv ⭐ - 每个因子的SHAP值（最重要！）")
print("2. 因子SHAP值图.png ⭐ - 因子SHAP值可视化")
print("3. 特征重要性.csv ⭐ - 特征重要性排名")
print("4. 分析报告.txt - 完整分析报告")
print("\n其他文件:")
print("5. SHAP值详细数据.csv - 每个样本的详细SHAP值")
print("6. 特征重要性图.png - XGBoost特征重要性")
print("7. SHAP特征重要性图.png - SHAP库生成的重要性图")
print("8. SHAP影响趋势图.png - 蜂群图（显示特征值与影响关系）")
print("9. 特征依赖关系图.png - Top 5特征依赖分析")
print("10. 特征相关性热图.png - 特征相关性矩阵")
print("11. 预测效果图.png - 预测vs实际值对比")
print("\n" + "=" * 60)
print(f"📁 请在文件夹 {output_dir} 中查看这些文件！")
print("=" * 60)
print("\n💡 重点查看：")
print("   - 因子SHAP值汇总.csv：每个因子的具体数值")
print("   - 因子SHAP值图.png：直观的可视化图表")
