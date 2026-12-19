"""Explore delivery durations, regional workload and open orders."""

# Phân tích khám phá: thời lượng giao, khối lượng theo khu vực và số đơn còn mở theo ngày.

import argparse
import json
from pathlib import Path

from pyspark.sql import functions as F

from .pipeline import open_spark


# Tính các bảng tóm tắt từ bảng đơn và bảng khu vực × 15 phút.
def summarize(orders, panel):
    # Tổng quan: số đơn, số tài xế, trung vị (p50) và p90 của thời lượng.
    # Dùng phân vị vì một số đơn rất lâu sẽ kéo lệch giá trị trung bình.
    coverage = orders.agg(
        F.count("*").alias("orders"), F.count("delivered_s").alias("completed"),
        F.countDistinct("region_id").alias("regions"), F.countDistinct("courier_id").alias("couriers"),
        F.count(F.when(F.col("courier_id").isNull(), 1)).alias("missing_courier"),
        F.percentile_approx(F.col("duration_s") / 60, [0.5, 0.9], 10000).alias("p50_p90_minutes"),
    ).first().asDict()
    # Các chỉ số tương tự theo từng khu vực.
    by_region = (
        orders.groupBy("region_id").agg(
            F.count("*").alias("orders"), F.count("delivered_s").alias("completed"),
            F.countDistinct("courier_id").alias("couriers"),
            F.percentile_approx(F.col("duration_s") / 60, [0.5, 0.9], 10000).alias("p50_p90_minutes"),
        )
        .orderBy(F.desc("orders"), "region_id").limit(10)
    )
    regions = [row.asDict() for row in by_region.collect()]

    # Số đơn của 10 tài xế nhiều đơn nhất.
    by_courier = orders.where(F.col("courier_id").isNotNull()).groupBy("courier_id").count().orderBy(
        F.desc("count"), "courier_id"
    ).limit(10)
    top_courier_orders = sum(row["count"] for row in by_courier.collect())
    # Mốc 00:00 là điểm kết thúc của ngày hôm trước, nên lùi 1 giây để xếp đúng ngày.
    day = F.to_date(F.col("window_end") - F.expr("INTERVAL 1 SECOND"))
    # Cộng các khu vực tại từng mốc 15 phút.
    by_boundary = panel.groupBy("window_end").agg(
        F.sum("accepted").alias("accepted"), F.sum("delivered").alias("delivered"),
        F.sum("in_transit").alias("open_orders"), F.max("in_transit").alias("max_region_open"),
    )
    daily = by_boundary.groupBy(day.alias("day")).agg(
        F.sum("accepted").alias("accepted"), F.sum("delivered").alias("delivered"),
        # Lấy số đơn còn mở tại mốc muộn nhất trong ngày.
        F.max_by("open_orders", "window_end").alias("open_at_end"),
        F.max("max_region_open").alias("max_region_open"),
    ).orderBy("day")
    days = [dict(row.asDict(), day=row.day.strftime("%m-%d")) for row in daily.collect()]
    hour = F.hour(F.timestamp_seconds("accepted_s"))
    # Thời lượng giao theo giờ nhận đơn.
    by_hour = (
        orders.groupBy(hour.alias("hour")).agg(
            F.count("*").alias("accepted"), F.count("delivered_s").alias("completed"),
            F.percentile_approx(F.col("duration_s") / 60, [0.5, 0.9], 10000).alias("p50_p90_minutes"),
        )
        .orderBy("hour")
    )
    hours = [row.asDict() for row in by_hour.collect()]
    return {"coverage": coverage, "regions": regions, "days": days, "hours": hours,
            "top10_courier_orders": top_courier_orders}


# Vẽ hai biểu đồ: luồng đơn theo ngày và thời lượng giao theo khu vực.
def figures(result):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    rows = result["days"]
    x = range(len(rows))
    flow, (ax, backlog) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    for key, label, color in [("accepted", "Accepted", "#126a76"), ("delivered", "Delivered", "#ab5421")]:
        ax.plot(x, [row[key] for row in rows], color=color, label=label, linewidth=1.2)
    ax.set(title="LaDe-D Jilin | Daily order flow", ylabel="Orders")
    ax.legend()
    backlog.plot(x, [row["open_at_end"] for row in rows], color="#514c95", linewidth=1.2)
    backlog.set(ylabel="Open at last daily slot", xlabel="Local month-day (MM-DD)")
    ticks = list(range(0, len(rows), max(1, len(rows) // 9)))
    backlog.set_xticks(ticks, [rows[i]["day"] for i in ticks])
    for axis in (ax, backlog):
        axis.grid(axis="y", alpha=.25)

    region_rows = [row for row in reversed(result["regions"]) if row["p50_p90_minutes"] is not None]
    region_plot, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    labels = [f"{row['region_id']} (n={row['completed']:,})" for row in region_rows]
    p50 = [row["p50_p90_minutes"][0] for row in region_rows]
    p90 = [row["p50_p90_minutes"][1] for row in region_rows]
    ax.barh(labels, p90, label="p90", color="#c7e1df")
    ax.barh(labels, p50, label="p50", color="#147977")
    ax.set(title=f"Delivery duration by region (showing {len(region_rows)})", xlabel="Minutes from acceptance to delivery")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    return {"lade_daily_flow": flow, "lade_region_duration": region_plot}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = args.run_dir.resolve()
    spark = open_spark()
    try:
        orders = spark.read.parquet((run / "batch_orders").as_uri())
        panel = spark.read.parquet((run / "batch_region_15m").as_uri())
        result = summarize(orders, panel)
        comparison_file = run / "normal/comparison.json"
        # Chỉ phân tích dữ liệu đã đối chiếu đạt và đúng số đơn.
        if comparison_file.is_file():
            comparison = json.loads(comparison_file.read_text(encoding="utf-8"))
            if result["coverage"]["orders"] != comparison["orders"] or not comparison["passed"]:
                raise RuntimeError("EDA order count does not match the reconciled run")
        (run / "eda.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        args.figures_dir.mkdir(exist_ok=True, parents=True)
        for name, figure in figures(result).items():
            figure.savefig(args.figures_dir / f"{name}.png", dpi=150)
            plt.close(figure)
        print("LADE_EDA_OK", result["coverage"])
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

