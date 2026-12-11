# -*- coding: utf-8 -*-
"""
02_forecast.py
香港私人住宅价格 —— 机器学习预测（梯度提升 + 递归多步预测）

方法：
- 目标：整体平均售价（15 个「等级×区域」序列的月度均值，港元/㎡）。
- 特征：时间趋势、月份（季节性）、滞后值（1/3/6/12 月）、滚动均值（3/6/12 月）。
- 模型：GradientBoostingRegressor（scikit-learn）。
- 验证：时间切分回测——用 2023 年底前数据训练，递归预测 2024–2026，与真实值对比。
- 输出：未来 12 个月（2026-11 至 2027-10）预测。

运行：python scripts/02_forecast.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
for d in (PROCESSED, FIGURES, TABLES):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

FEATURES = ["t", "month", "lag_1", "lag_3", "lag_6", "lag_12",
            "roll_mean_3", "roll_mean_6", "roll_mean_12"]
TEST_START = "2024-01-01"


def load_overall() -> pd.DataFrame:
    prices = pd.read_csv(PROCESSED / "prices_tidy.csv", parse_dates=["date"])
    return prices.groupby("date")["value"].mean().rename("value").to_frame()


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """由 value 序列生成时间/滞后/滚动特征。"""
    out = df.copy()
    out["t"] = np.arange(len(out))
    out["month"] = out.index.month
    for lag in [1, 3, 6, 12]:
        out[f"lag_{lag}"] = out["value"].shift(lag)
    for w in [3, 6, 12]:
        out[f"roll_mean_{w}"] = out["value"].shift(1).rolling(w).mean()
    return out


def fit_model(train: pd.DataFrame) -> GradientBoostingRegressor:
    feat = make_features(train).dropna()
    X, y = feat[FEATURES], feat["value"]
    model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42
    )
    model.fit(X, y)
    return model


def recursive_forecast(model: GradientBoostingRegressor, hist: pd.DataFrame,
                       n_steps: int) -> pd.Series:
    """以 hist 为历史，递归预测未来 n_steps 个月（预测值作为后续滞后输入）。"""
    cur = hist.copy()
    preds = []
    for _ in range(n_steps):
        feat = make_features(cur)
        x = feat.iloc[[-1]][FEATURES]
        y = float(model.predict(x)[0])
        next_date = cur.index[-1] + pd.DateOffset(months=1)
        cur = pd.concat([cur, pd.DataFrame({"value": [y]}, index=[next_date])])
        preds.append((next_date, y))
    return pd.Series(dict(preds))


def main() -> None:
    df = load_overall()

    train = df[df.index < TEST_START]
    test = df[df.index >= TEST_START]
    model = fit_model(train)

    # 回测：递归预测测试期（2024–2026）
    pred_test = recursive_forecast(model, train, len(test))
    pred_test = pred_test[pred_test.index.isin(test.index)]
    actual_test = test["value"]
    common = pred_test.index.intersection(actual_test.index)
    y_true, y_pred = actual_test.loc[common], pred_test.loc[common]
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

    print(f"回测（{y_true.index.min():%Y-%m} ~ {y_true.index.max():%Y-%m}，{len(common)} 个月）")
    print(f"  MAE  = {mae:,.0f} 港元/㎡")
    print(f"  RMSE = {rmse:,.0f} 港元/㎡")
    print(f"  MAPE = {mape:.2f}%")

    # 回测图
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df.index, df["value"], color="#888", lw=1.2, label="实际值（全部历史）")
    ax.plot(actual_test.index, actual_test.values, color="#1f77b4", lw=2, label="实际值（测试期）")
    ax.plot(pred_test.index, pred_test.values, color="#d62728", lw=1.6, ls="--", label="递归预测")
    ax.axvline(pd.Timestamp(TEST_START), color="#999", ls=":", lw=1)
    ax.set_title(f"回测验证：递归预测 vs 实际（MAPE={mape:.1f}%）")
    ax.set_ylabel("平均售价（港元/㎡）")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "回测验证.png", dpi=150)
    plt.close(fig)
    print("已生成 回测验证.png")

    # 全量重训 + 未来 12 个月预测
    model_full = fit_model(df)
    forecast = recursive_forecast(model_full, df, 12)

    # 未来预测图
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df.index, df["value"], color="#1f77b4", lw=1.6, label="历史实际值")
    ax.plot(forecast.index, forecast.values, color="#d62728", lw=2, ls="--", marker="o", ms=3,
            label="未来 12 个月预测")
    ax.set_title("香港整体住宅平均售价预测（2026-11 至 2027-10）")
    ax.set_ylabel("平均售价（港元/㎡）")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIGURES / "未来12个月预测.png", dpi=150)
    plt.close(fig)
    print("已生成 未来12个月预测.png")

    # 预测结果表
    out = forecast.reset_index()
    out.columns = ["date", "predicted_price_hkd_per_m2"]
    out["date"] = out["date"].dt.strftime("%Y-%m")
    out["predicted_price_hkd_per_m2"] = out["predicted_price_hkd_per_m2"].round(0)
    out.to_csv(TABLES / "未来12个月预测.csv", index=False, encoding="utf-8-sig")
    print("\n未来 12 个月预测：")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
