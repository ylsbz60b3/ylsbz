"""
数据质量诊断脚本
在运行主分析之前，使用此脚本检查数据质量
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 70)
print("数据质量诊断报告")
print("=" * 70)

# 1. 读取数据
data_path = r"D:\糖尿病\1113\清洗后的数据.xlsx"
print(f"\n正在读取数据: {data_path}")

try:
    df = pd.read_excel(data_path)
    print("✓ 数据读取成功")
except Exception as e:
    print(f"✗ 数据读取失败: {e}")
    exit(1)

# 设置输出目录为数据文件所在目录
import os
output_dir = os.path.dirname(data_path)
print(f"输出目录: {output_dir}")

# 2. 基本信息
print("\n" + "=" * 70)
print("1. 基本信息")
print("=" * 70)
print(f"样本数量: {len(df)}")
print(f"特征数量: {len(df.columns)}")
print(f"\n列名: {df.columns.tolist()}")

# 检查样本量
if len(df) < 50:
    print("⚠️ 警告: 样本量较少 (< 50)，可能影响模型稳定性")
elif len(df) < 100:
    print("⚠️ 注意: 样本量偏少 (< 100)，建议增加数据")
else:
    print(f"✓ 样本量充足 ({len(df)} 个样本)")

# 3. 缺失值分析
print("\n" + "=" * 70)
print("2. 缺失值分析")
print("=" * 70)

missing_counts = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    '列名': df.columns,
    '缺失数量': missing_counts.values,
    '缺失比例(%)': missing_percent.values
})
missing_df = missing_df[missing_df['缺失数量'] > 0].sort_values('缺失数量', ascending=False)

if len(missing_df) == 0:
    print("✓ 无缺失值")
else:
    print(f"发现 {len(missing_df)} 个列存在缺失值:")
    print(missing_df.to_string(index=False))
    
    if (missing_percent > 50).any():
        print("\n⚠️ 严重警告: 某些列缺失率超过50%，建议考虑删除这些列")
    elif (missing_percent > 20).any():
        print("\n⚠️ 警告: 某些列缺失率超过20%，需要注意")

# 4. 目标变量分析
print("\n" + "=" * 70)
print("3. 目标变量(HbA1c)分析")
print("=" * 70)

if 'hba1c' in df.columns:
    y = df['hba1c']
    
    print(f"均值: {y.mean():.4f}")
    print(f"标准差: {y.std():.4f}")
    print(f"最小值: {y.min():.4f}")
    print(f"最大值: {y.max():.4f}")
    print(f"中位数: {y.median():.4f}")
    print(f"四分位距: {y.quantile(0.75) - y.quantile(0.25):.4f}")
    
    # 检查异常值
    z_scores = np.abs(stats.zscore(y.dropna()))
    outliers = (z_scores > 3).sum()
    print(f"\n异常值数量 (|Z-score| > 3): {outliers}")
    if outliers > 0:
        print(f"⚠️ 发现 {outliers} 个异常值，占比 {outliers/len(y)*100:.2f}%")
    
    # 检查分布
    skewness = y.skew()
    kurtosis = y.kurtosis()
    print(f"\n偏度 (Skewness): {skewness:.4f}")
    print(f"峰度 (Kurtosis): {kurtosis:.4f}")
    
    if abs(skewness) > 1:
        print("⚠️ 数据偏度较大，可能需要转换")
    if abs(kurtosis) > 3:
        print("⚠️ 数据峰度较大，存在较多极端值")
    
    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # 直方图
    axes[0].hist(y.dropna(), bins=30, edgecolor='black', alpha=0.7)
    axes[0].axvline(y.mean(), color='red', linestyle='--', linewidth=2, label='均值')
    axes[0].axvline(y.median(), color='green', linestyle='--', linewidth=2, label='中位数')
    axes[0].set_xlabel('HbA1c')
    axes[0].set_ylabel('频数')
    axes[0].set_title('HbA1c分布直方图')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # 箱线图
    axes[1].boxplot(y.dropna(), vert=True)
    axes[1].set_ylabel('HbA1c')
    axes[1].set_title('HbA1c箱线图')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'HbA1c分布诊断.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ HbA1c分布图已保存: {output_path}")
    plt.close()
    
else:
    print("✗ 未找到'hba1c'列")

# 5. 特征变量分析
print("\n" + "=" * 70)
print("4. 特征变量分析")
print("=" * 70)

features = ['BMI', '年龄', 'NDVI', 'ACC', 'NTL', 'SO2', 'NO2', 'O3', 
            'PM2_5', 'PM10', 'PRE', 'TEM', 'WET']

existing_features = [f for f in features if f in df.columns]
missing_features = [f for f in features if f not in df.columns]

if missing_features:
    print(f"⚠️ 警告: 以下特征未找到: {missing_features}")

print(f"\n找到 {len(existing_features)} 个特征:")

# 统计每个特征
feature_stats = []
for feature in existing_features:
    data = df[feature]
    stats_dict = {
        '特征': feature,
        '均值': data.mean(),
        '标准差': data.std(),
        '最小值': data.min(),
        '最大值': data.max(),
        '缺失值': data.isnull().sum(),
        '零值数': (data == 0).sum()
    }
    feature_stats.append(stats_dict)

stats_df = pd.DataFrame(feature_stats)
print("\n特征统计摘要:")
print(stats_df.to_string(index=False))

# 检查零值过多的特征
zero_heavy = stats_df[stats_df['零值数'] / len(df) > 0.5]
if len(zero_heavy) > 0:
    print(f"\n⚠️ 警告: 以下特征的零值超过50%:")
    print(zero_heavy[['特征', '零值数']].to_string(index=False))

# 6. 特征与目标变量的相关性
print("\n" + "=" * 70)
print("5. 特征与HbA1c的相关性")
print("=" * 70)

if 'hba1c' in df.columns and len(existing_features) > 0:
    correlations = []
    for feature in existing_features:
        if df[feature].std() > 0:  # 避免标准差为0的特征
            corr = df[feature].corr(df['hba1c'])
            correlations.append({
                '特征': feature,
                '相关系数': corr,
                '绝对值': abs(corr)
            })
    
    corr_df = pd.DataFrame(correlations).sort_values('绝对值', ascending=False)
    print("\n相关性排名:")
    print(corr_df[['特征', '相关系数']].to_string(index=False))
    
    # 检查相关性
    max_corr = corr_df['绝对值'].max()
    if max_corr < 0.1:
        print("\n⚠️ 警告: 所有特征与HbA1c的相关性都很弱 (< 0.1)")
        print("   这可能导致模型预测能力有限")
    elif max_corr < 0.3:
        print("\n⚠️ 注意: 特征与HbA1c的相关性较弱 (< 0.3)")
    
    # 可视化相关性
    plt.figure(figsize=(10, 6))
    plt.barh(corr_df['特征'], corr_df['相关系数'])
    plt.xlabel('与HbA1c的相关系数')
    plt.title('特征与HbA1c的相关性')
    plt.axvline(0, color='black', linewidth=0.5)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    output_path = os.path.join(output_dir, '特征相关性诊断.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ 特征相关性图已保存: {output_path}")
    plt.close()

# 7. 多重共线性检查
print("\n" + "=" * 70)
print("6. 多重共线性检查")
print("=" * 70)

if len(existing_features) > 1:
    X = df[existing_features].dropna()
    corr_matrix = X.corr()
    
    # 找出高度相关的特征对
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.8:
                high_corr_pairs.append({
                    '特征1': corr_matrix.columns[i],
                    '特征2': corr_matrix.columns[j],
                    '相关系数': corr_matrix.iloc[i, j]
                })
    
    if len(high_corr_pairs) > 0:
        print(f"⚠️ 发现 {len(high_corr_pairs)} 对高度相关的特征 (|r| > 0.8):")
        high_corr_df = pd.DataFrame(high_corr_pairs)
        print(high_corr_df.to_string(index=False))
        print("\n建议: 考虑移除其中一个特征以减少多重共线性")
    else:
        print("✓ 未发现严重的多重共线性问题")

# 8. 数据变异性检查
print("\n" + "=" * 70)
print("7. 数据变异性检查")
print("=" * 70)

low_variance_features = []
for feature in existing_features:
    cv = df[feature].std() / df[feature].mean() if df[feature].mean() != 0 else 0
    if cv < 0.1:
        low_variance_features.append({
            '特征': feature,
            '变异系数': cv
        })

if len(low_variance_features) > 0:
    print("⚠️ 以下特征的变异性很低 (变异系数 < 0.1):")
    lv_df = pd.DataFrame(low_variance_features)
    print(lv_df.to_string(index=False))
    print("\n低变异性特征对模型贡献可能有限")
else:
    print("✓ 所有特征都有足够的变异性")

# 9. 总结和建议
print("\n" + "=" * 70)
print("8. 诊断总结和建议")
print("=" * 70)

issues = []
recommendations = []

# 样本量
if len(df) < 100:
    issues.append("样本量偏少")
    recommendations.append("尝试收集更多数据以提高模型稳定性")

# 缺失值
if len(missing_df) > 0:
    issues.append("存在缺失值")
    recommendations.append("当前脚本会用均值填充，也可考虑其他插补方法")

# 相关性
if 'hba1c' in df.columns and len(existing_features) > 0:
    max_corr = corr_df['绝对值'].max()
    if max_corr < 0.3:
        issues.append("特征与目标变量相关性较弱")
        recommendations.append("考虑添加更多相关特征或进行特征工程")
        recommendations.append("查看'模型优化指南.md'了解特征工程方法")

# 多重共线性
if len(high_corr_pairs) > 0:
    issues.append("存在多重共线性")
    recommendations.append("考虑移除高度相关的特征之一")

# 低变异性
if len(low_variance_features) > 0:
    issues.append("部分特征变异性低")
    recommendations.append("可以考虑移除变异系数很低的特征")

if len(issues) == 0:
    print("✓ 数据质量良好，可以进行建模")
else:
    print("发现以下问题:")
    for i, issue in enumerate(issues, 1):
        print(f"  {i}. {issue}")
    
    print("\n建议:")
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec}")

print("\n" + "=" * 70)
print("数据诊断完成！")
print("=" * 70)
print(f"\n诊断结果已保存到: {output_dir}")
print("\n生成的文件:")
print("  - HbA1c分布诊断.png")
print("  - 特征相关性诊断.png")
print("\n下一步: 运行 python xgboost_analysis.py 进行完整分析")
print(f"所有分析结果都将保存到: {output_dir}")
