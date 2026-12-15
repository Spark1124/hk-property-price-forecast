# 香港私人住宅价格趋势分析与预测

**Hong Kong Private Residential Price Trend Analysis & Forecasting**

分析差饷物业估价署（RVD）公开的香港私人住宅月度售价与租金数据（1999–2026），用 pandas 做清洗与探索性分析，用 scikit-learn 梯度提升模型对未来价格做预测，并通过时间切分回测评估模型表现。

---

## 项目亮点

- **27 年完整价格叙事**：1999–2026 年整体平均售价从约 4.96 万涨到 15.8 万港元/㎡，累计 **3.2 倍**，其间完整穿越 SARS（2003）、金融海啸（2008）、疫情（2020）三轮周期。
- **多维度探索**：按区域（港岛/九龙/新界）× 面积等级（A–E，<40㎡ 至 ≥160㎡）拆解价格结构，并用**租金收益率**作为估值指标。
- **机器学习预测**：梯度提升回归 + 滞后/滚动/季节性特征，**递归多步预测**未来 12 个月，时间切分回测 **MAPE 6.05%**。
- **可复现**：两条脚本一键从原始 CSV 重跑，环境依赖仅 pandas / numpy / matplotlib / scikit-learn。

## 核心结论

| 指标 | 结果 |
| --- | --- |
| 整体均价（1999-01 → 2026-10） | 49,621 → 157,933 港元/㎡（**3.2 倍**） |
| 历史峰值 / 谷值 | 2021-08 约 20.3 万 / 2003-05 约 3.0 万 |
| 最新同比涨跌幅 | **+8.9%** |
| 租金收益率（当前） | 约 **3.1%**（历史区间约 2%–6%） |
| 区域涨幅差异 | 港岛 3.3× · 九龙 3.6× · 新界 2.6× |
| 预测回测误差 | **MAPE 6.05%**（2024–2026，34 个月） |
| 未来 12 个月预测 | 约 15.6–16.2 万港元/㎡ |

## 图表展示

### 整体价格走势（含周期标注）
![整体价格走势](outputs/figures/整体价格走势.png)

### 各区价格走势
![各区价格走势](outputs/figures/各区价格走势.png)

### 租金收益率（估值指标）
![租金收益率](outputs/figures/租金收益率.png)

### 回测验证（递归预测 vs 实际）
![回测验证](outputs/figures/回测验证.png)

### 未来 12 个月预测
![未来12个月预测](outputs/figures/未来12个月预测.png)

## 数据说明

数据来自差饷物业估价署（Rating and Valuation Department）「物业市场统计资料」，经 [DATA.GOV.HK](https://data.gov.hk) 开放下载（[数据集页面](https://data.gov.hk/en-data/dataset/hk-rvd-tsinfo_rvd-property-market-statistics)）：

> 完整分析流程见 [analysis.ipynb](analysis.ipynb)。

- `prices_monthly.csv`：私人住宅**每月平均售价**（港元/㎡），按面积等级 × 区域，自 1999 年。
- `rentals_monthly.csv`：私人住宅**每月平均租金**（港元/㎡），同上。

面积等级：A <40㎡ · B 40–70㎡ · C 70–100㎡ · D 100–160㎡ · E ≥160㎡；区域：香港岛 / 九龙 / 新界。

## 方法论

1. **清洗**（`01_clean_and_eda.py`）：宽表 → 长表，解析日期，`-`（该月无成交）按缺失处理。
2. **探索性分析**：整体/区域/等级价格走势、同比涨跌幅、租金收益率，识别周期节点。
3. **预测**（`02_forecast.py`）：
   - 目标：15 个「等级×区域」序列的月度均值；
   - 特征：时间趋势、月份、滞后值（1/3/6/12 月）、滚动均值（3/6/12 月）；
   - 模型：`GradientBoostingRegressor`；
   - 验证：用 2023 年底前数据训练，**递归**预测 2024–2026 与真实值对比；
   - 输出：未来 12 个月预测。

## 项目结构

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── raw/            # RVD 原始 CSV
│   └── processed/      # 清洗后的长表
├── scripts/
│   ├── 01_clean_and_eda.py   # 清洗 + EDA
│   └── 02_forecast.py        # 预测 + 回测
└── outputs/
    ├── figures/        # 7 张图表
    └── tables/         # 汇总表
```

## 快速开始

```bash
pip install -r requirements.txt

python scripts/01_clean_and_eda.py   # 清洗 + EDA 图表
python scripts/02_forecast.py        # 预测 + 回测
```

## 技术栈

- Python 3.13
- pandas / numpy（数据清洗与特征工程）
- matplotlib（可视化）
- scikit-learn（梯度提升回归）

## License

[MIT](LICENSE)
