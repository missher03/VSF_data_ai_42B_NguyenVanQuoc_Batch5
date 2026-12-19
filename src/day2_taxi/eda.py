"""Create Day 2 EDA summaries and figures from validated pickup counts."""

# Phân tích khám phá trên bảng batch đã đối chiếu: theo ngày, theo thứ × giờ, theo khu vực.
# Spark tổng hợp dữ liệu lớn, Python chỉ nhận bảng kết quả nhỏ để vẽ.

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

from pyspark.sql import functions as F

from .pipeline import LOCAL, open_spark, read_zones

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# Tính mọi con số dùng cho biểu đồ và báo cáo.
def summarize(spark, batch, zones, start, end):
    counts = (
        batch.select(
            "pickup_location_id", "pickup_count",
            F.to_date("window_start").alias("pickup_date"),
            F.hour("window_start").alias("hour"),
        )
        # Bảng này được tổng hợp nhiều lần nên giữ trong bộ nhớ.
        .persist()
    )
    try:
        daily_rows = counts.groupBy("pickup_date").sum("pickup_count").collect()
        totals = {row.pickup_date: row["sum(pickup_count)"] for row in daily_rows}
        # Tạo đủ danh sách ngày. Ngày không có chuyến nào được ghi là 0 thay vì bị thiếu.
        days = [start + timedelta(days=i) for i in range((end - start).days)]
        daily = [(day.isoformat(), totals.get(day, 0)) for day in days]
        # Số lần mỗi thứ xuất hiện trong tháng. Dùng làm mẫu số để các thứ so sánh được với nhau.
        weekday_days = [sum(day.weekday() == idx for day in days) for idx in range(7)]
        hourly = counts.groupBy(F.weekday("pickup_date").alias("weekday"), "hour").sum("pickup_count")
        # Ma trận 7 thứ × 24 giờ, mỗi ô là số lượt đón trung bình mỗi ngày.
        heatmap = [[0.0] * 24 for _ in WEEKDAYS]
        for row in hourly.collect():
            heatmap[row.weekday][row.hour] = row["sum(pickup_count)"] / weekday_days[row.weekday]
        top_zones = [
            row.asDict()
            for row in counts.groupBy("pickup_location_id")
            .agg(F.sum("pickup_count").alias("pickup_count"))
            .orderBy(F.desc("pickup_count"), "pickup_location_id")
            # Lấy top 10 trước rồi mới join tên khu vực, để phép join rất nhỏ.
            .limit(10)
            .join(F.broadcast(zones), "pickup_location_id")
            .orderBy(F.desc("pickup_count"), "pickup_location_id")
            .collect()
        ]
        weekday = [totals.get(day, 0) for day in days if day.weekday() < 5]
        weekend = [totals.get(day, 0) for day in days if day.weekday() >= 5]
        peak_day, peak_daily_count = max(daily, key=lambda row: row[1])
        # Tìm ô cao nhất trong ma trận thứ × giờ.
        peak_avg, peak_weekday, peak_hour = max(
            (value, WEEKDAYS[idx], hour)
            for idx, hours in enumerate(heatmap)
            for hour, value in enumerate(hours)
        )
        return {
            "daily": daily,
            "heatmap": heatmap,
            "top_zones": top_zones,
            "weekday_daily_avg": round(sum(weekday) / len(weekday), 2) if weekday else None,
            "weekend_daily_avg": round(sum(weekend) / len(weekend), 2) if weekend else None,
            "peak_day": peak_day,
            "peak_daily_count": peak_daily_count,
            "peak_avg_hour": {"weekday": peak_weekday, "hour": peak_hour, "avg_pickups": round(peak_avg, 2)},
        }
    finally:
        # Trả bộ nhớ dù phần tính toán thành công hay lỗi.
        counts.unpersist()


# Vẽ ba biểu đồ: lượt đón theo ngày, heatmap thứ × giờ, 10 khu vực đông nhất.
def make_figures(summary):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    dates, counts = zip(*summary["daily"])
    daily_fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.plot([date.fromisoformat(day).day for day in dates], counts, marker=".", color="#096a75")
    ax.set(title="NYC Yellow Taxi pickups by day · January 2025", xlabel="Day of month", ylabel="Pickups")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", alpha=0.25)

    heatmap_fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    image = ax.imshow(summary["heatmap"], aspect="auto", cmap="YlGnBu")
    ax.set(yticks=range(7), yticklabels=WEEKDAYS, xticks=range(0, 24, 2))
    ax.set(title="Average pickups by weekday and hour", xlabel="New York local hour")
    heatmap_fig.colorbar(image, ax=ax, label="Pickups per day")

    zone_fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    top = summary["top_zones"][::-1]
    labels = [f"{row['Zone']} ({row['pickup_location_id']})" for row in top]
    bars = ax.barh(labels, [row["pickup_count"] for row in top], color="#127d69")
    ax.set(title="Ten busiest pickup zones · January 2025", xlabel="Pickups")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.bar_label(bars, labels=[f"{row['pickup_count']:,}" for row in top], padding=3, fontsize=8)
    ax.margins(x=0.16)
    return {"daily_pickups": daily_fig, "weekday_hour": heatmap_fig, "top_zones": zone_fig}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    # Agg: vẽ thẳng ra tệp ảnh, không cần mở cửa sổ.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = args.run_dir.resolve()
    # Lấy khoảng ngày từ chính lần chạy pipeline để hai bên luôn khớp phạm vi.
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    spark = open_spark()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        batch = spark.read.parquet((run_dir / "batch_15m").as_uri())
        zones = read_zones(spark, LOCAL / "raw")
        summary = summarize(
            spark, batch, zones, date.fromisoformat(metrics["start"]), date.fromisoformat(metrics["end_exclusive"])
        )
        (run_dir / "eda_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in make_figures(summary).items():
            figure.savefig(args.figures_dir / f"{name}.png", dpi=150)
            plt.close(figure)
        print("EDA_OK", {key: summary[key] for key in ("peak_day", "peak_daily_count", "peak_avg_hour")})
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

