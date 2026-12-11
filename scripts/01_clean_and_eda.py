# -*- coding: utf-8 -*-
"""
01_clean_and_eda.py
香港私人住宅价格 —— 数据清洗与探索性分析（EDA）

数据来源：差饷物业估价署（RVD）「物业市场统计资料」
- 私人住宅每月平均售价 / 租金，按面积等级（A–E）× 区域（港岛/九龙/新界），自 1999 年起。

做了什么：
1. 清洗宽表 → 长表（date, region, class, value），处理缺失（"-"）。
2. 保存清洗后的数据到 data/processed/。
3. 生成 EDA 图表到 outputs/figures/，汇总表到 outputs/tables/。

运行：python scripts/01_clean_and_eda.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
for d in (PROCESSED, FIGURES, TABLES):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

REGION_CN = {"Hong Kong": "香港岛", "Kowloon": "九龙", "New Territories": "新界"}
CLASS_CN = {"A": "A (<40㎡)", "B": "B (40–70㎡)", "C": "C (70–100㎡)",
            "D": "D (100–160㎡)", "E": "E (≥160㎡)"}
REGION_COLOR = {"香港岛": "#c44e52", "九龙": "#4c72b0", "新界": "#55a868"}


def load_tidy(kind: str) -> pd.DataFrame:
    """读取宽表 CSV → 长表 (date, region, class, value)。kind: 'prices' 或 'rentals'。"""
    fname = "prices_monthly.csv" if kind == "prices" else "rentals_monthly.csv"
    df = pd.read_csv(RAW / fname, skiprows=1)
    df["date"] = pd.to_datetime(df["Month"], format="%m-%Y")
    value_cols = [c for c in df.columns if c != "Month" and "Remarks" not in c]
    long = df.melt(id_vars=["date"], value_vars=value_cols, var_name="col", value_name="value")
    parts = long["col"].str.split(" ", n=2)
    long["class"] = parts.str[1]
    long["region"] = parts.str[2].map(REGION_CN)
    long["value"] = pd.to_numeric(long["value"].replace("-", pd.NA), errors="coerce")
    return long[["date", "region", "class", "value"]].dropna(subset=["value"])


def monthly_overall(long: pd.DataFrame) -> pd.DataFrame:
    """每月整体平均（对 15 个 series 取平均，忽略缺失）。"""
    return long.groupby("date")["value"].mean().reset_index(name="value")


def fig_overall_index(idx: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(idx["date"], idx["value"], color="#1f77b4", lw=2)
    # 主要回调事件背景
    for start, end, label, color in [
        ("2003-02-01", "2003-07-01", "SARS", "#ffe0e0"),
        ("2008-09-01", "2009-06-01", "金融海啸", "#e8e8e8"),
        ("2019-07-01", "2020-06-01", "社会事件+疫情", "#fff3cd"),
        ("2022-06-01", "2022-12-01", "加息周期", "#e0f0ff"),
    ]:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=color, alpha=0.6, lw=0)
        ax.text(pd.Timestamp(start), idx["value"].max() * 0.98, label, ha="left",
                va="top", fontsize=8, color="#666")
    ax.set_title("香港私人住宅平均售价走势（1999–2026，港元/㎡）")
    ax.set_ylabel("平均售价（港元/㎡）")
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIGURES / "整体价格走势.png", dpi=150)
    plt.close(fig)
    print("已生成 整体价格走势.png")


def fig_by_region(long: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    for region in ["香港岛", "九龙", "新界"]:
        s = long[long["region"] == region].groupby("date")["value"].mean()
        ax.plot(s.index, s.values, label=region, color=REGION_COLOR[region], lw=1.6)
    ax.set_title("各区平均售价走势（港元/㎡）")
    ax.set_ylabel("平均售价（港元/㎡）")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIGURES / "各区价格走势.png", dpi=150)
    plt.close(fig)
    print("已生成 各区价格走势.png")


def fig_by_class(long: pd.DataFrame) -> None:
    # 以 1999-01 为基期（=100）比较各等级涨幅
    base = long[long["date"] == long["date"].min()].groupby("class")["value"].mean()
    fig, ax = plt.subplots(figsize=(12, 5))
    for c in ["A", "B", "C", "D", "E"]:
        s = long[long["class"] == c].groupby("date")["value"].mean()
        ax.plot(s.index, s.values / base[c] * 100, label=CLASS_CN[c], lw=1.4)
    ax.axhline(100, color="#999", ls="--", lw=0.8)
    ax.set_title("各面积等级价格指数（1999-01=100）")
    ax.set_ylabel("价格指数")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIGURES / "各等级价格指数.png", dpi=150)
    plt.close(fig)
    print("已生成 各等级价格指数.png")


def fig_rental_yield(price_idx: pd.DataFrame, rent_idx: pd.DataFrame) -> None:
    df = pd.merge(price_idx, rent_idx, on="date", suffixes=("_price", "_rent"))
    df["yield"] = df["value_rent"] * 12 / df["value_price"] * 100  # 年租金收益率 %
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["date"], df["yield"], color="#8c564b", lw=1.6)
    ax.set_title("香港住宅租金收益率（1999–2026，%）")
    ax.set_ylabel("年租金收益率（%）")
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIGURES / "租金收益率.png", dpi=150)
    plt.close(fig)
    print("已生成 租金收益率.png")
    df[["date", "yield"]].to_csv(TABLES / "租金收益率_月度.csv", index=False, encoding="utf-8-sig")


def fig_yoy(idx: pd.DataFrame) -> None:
    yoy = idx.set_index("date")["value"].pct_change(12) * 100
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(yoy.index, yoy.values, color="#2ca02c", lw=1.2)
    ax.axhline(0, color="#999", ls="--", lw=0.8)
    ax.set_title("香港住宅价格同比涨跌幅（%，12 个月）")
    ax.set_ylabel("同比涨跌幅（%）")
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIGURES / "同比涨跌幅.png", dpi=150)
    plt.close(fig)
    print("已生成 同比涨跌幅.png")


def main() -> None:
    prices = load_tidy("prices")
    rentals = load_tidy("rentals")
    prices.to_csv(PROCESSED / "prices_tidy.csv", index=False, encoding="utf-8-sig")
    rentals.to_csv(PROCESSED / "rentals_tidy.csv", index=False, encoding="utf-8-sig")
    print(f"清洗完成：价格 {prices.shape[0]} 条，租金 {rentals.shape[0]} 条")

    idx = monthly_overall(prices)
    rent_idx = monthly_overall(rentals)

    # 最新一个月各区域 × 等级价格（透视表）
    latest = prices[prices["date"] == prices["date"].max()]
    pivot = latest.pivot_table(index="class", columns="region", values="value", aggfunc="mean")
    pivot.index = [CLASS_CN[c] for c in pivot.index]
    pivot = pivot[["香港岛", "九龙", "新界"]].round(0)
    pivot.to_csv(TABLES / "最新月度各区各等级售价.csv", encoding="utf-8-sig")
    print("\n最新月度各区各等级平均售价（港元/㎡）：")
    print(pivot.to_string())

    fig_overall_index(idx)
    fig_by_region(prices)
    fig_by_class(prices)
    fig_rental_yield(idx, rent_idx)
    fig_yoy(idx)
    print("\n全部图表已生成到", FIGURES)


if __name__ == "__main__":
    main()
