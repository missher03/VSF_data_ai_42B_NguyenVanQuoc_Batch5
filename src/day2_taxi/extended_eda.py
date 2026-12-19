"""Analyze concentration, hotspot stability and trip quality for Day 2."""

# Phân tích sâu hơn: mức tập trung, độ ổn định của điểm nóng và chất lượng các cột chuyến đi.

import argparse
import json
from collections import Counter
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from statistics import mean

from pyspark.sql import Window, functions as F

from .pipeline import LOCAL, open_spark, read_zones


# Phân tích theo khu vực, dựa trên bảng đếm 15 phút.
def analyze_patterns(batch, zones, start, end):
    trips = (
        batch.select(
            "pickup_location_id", "pickup_count",
            F.to_date("window_start").alias("day"),
            F.hour("window_start").alias("hour"),
        )
        .persist()
    )
    days = [start + timedelta(days=i) for i in range((end - start).days)]
    # Đếm số ngày cuối tuần và ngày thường để tính trung bình mỗi ngày.
    weekend_days = sum(day.weekday() >= 5 for day in days)
    workdays = len(days) - weekend_days
    if not weekend_days or not workdays:
        raise ValueError("Extended EDA needs both weekday and weekend data")
    try:
        # F.weekday: 0 là thứ Hai, nên 5 và 6 là cuối tuần.
        local_day_index = F.weekday("day")
        weekend = local_day_index >= 5
        # Thêm mã khu vực vào thứ tự để kết quả không đổi khi hai khu bằng điểm.
        ranking = Window.orderBy(F.desc("pickups"), "pickup_location_id")
        # Mỗi khu vực một dòng: tổng lượt, trung bình theo loại ngày, số ô 15 phút có khách.
        zonal = (
            trips.groupBy("pickup_location_id").agg(
                F.sum("pickup_count").alias("pickups"),
                (F.sum(F.when(weekend, F.col("pickup_count")).otherwise(0)) / weekend_days).alias("weekend_daily"),
                (F.sum(F.when(~weekend, F.col("pickup_count")).otherwise(0)) / workdays).alias("weekday_daily"),
                F.count("*").alias("nonzero_slots"),
                F.percentile_approx("pickup_count", 0.95).alias("p95_nonzero_slot"),
            )
            .withColumn("rank", F.row_number().over(ranking))
            .join(F.broadcast(zones), "pickup_location_id")
            .orderBy("rank")
        )
        zone_rows = [row.asDict() for row in zonal.collect()]
        total = sum(row["pickups"] for row in zone_rows)
        # Cộng dồn lượt đón theo quận.
        borough_counts = Counter()
        for row in zone_rows:
            borough_counts[row["Borough"]] += row["pickups"]

        # Lấy top 10 của từng ngày bằng window function: đánh hạng riêng trong mỗi ngày.
        by_day = trips.groupBy("day", "pickup_location_id").agg(F.sum("pickup_count").alias("pickups"))
        daily_rank = Window.partitionBy("day").orderBy(F.desc("pickups"), "pickup_location_id")
        daily_top = (
            by_day.withColumn("rank", F.row_number().over(daily_rank))
            .where("rank <= 10").groupBy("day").agg(F.collect_set("pickup_location_id").alias("zone_ids"))
            .orderBy("day").collect()
        )
        # Mỗi khu vực lọt top 10 bao nhiêu ngày.
        appearances = Counter(zone_id for row in daily_top for zone_id in row.zone_ids)
        # Hai ngày liền kề có bao nhiêu khu chung trong top 10. Càng gần 10 thì điểm nóng càng ổn định.
        overlaps = [len(set(a.zone_ids) & set(b.zone_ids)) for a, b in pairwise(daily_top)]

        population = zone_rows[:10]
        focus_ids = [row["pickup_location_id"] for row in population]
        # Đường theo giờ của 10 khu dẫn đầu, tách ngày thường và cuối tuần.
        hourly = (
            trips.where(F.col("pickup_location_id").isin(focus_ids))
            .withColumn("weekend", weekend)
            .groupBy("pickup_location_id", "weekend", "hour")
            .agg(F.sum("pickup_count").alias("pickups"))
            .collect()
        )
        curves = {(row["pickup_location_id"], row.weekend, row.hour): row.pickups for row in hourly}
        for row in population:
            zone_id = row["pickup_location_id"]
            row["appearances_daily_top10"] = appearances[zone_id]
            # Tỷ lệ ô 15 phút không có lượt đón nào (mỗi ngày có 96 ô).
            row["zero_slot_share"] = 1 - row["nonzero_slots"] / (len(days) * 96)
            row["weekday_hourly"] = [curves.get((zone_id, False, h), 0) / workdays for h in range(24)]
            row["weekend_hourly"] = [curves.get((zone_id, True, h), 0) / weekend_days for h in range(24)]
            row["weekend_delta_pct"] = 100 * (row["weekend_daily"] / row["weekday_daily"] - 1)
        return {
            "zone_count": len(zone_rows),
            "total": total,
            "top10_share": sum(row["pickups"] for row in population) / total,
            "boroughs": [{"name": key, "pickups": n, "share": n / total} for key, n in borough_counts.most_common()],
            "mean_daily_top10_overlap": mean(overlaps),
            "min_daily_top10_overlap": min(overlaps),
            "top10": population,
        }
    finally:
        trips.unpersist()


# Đếm các giá trị đáng ngờ ở thời lượng, quãng đường và cước. Chỉ đếm, không xóa dòng.
def audit_trip_fields(spark, zones, raw_dir, start, end):
    source = spark.read.parquet((raw_dir / "yellow_tripdata_2025-01.parquet").as_uri())
    in_scope = source.withColumn("pickup_at", F.col("tpep_pickup_datetime").cast("timestamp")).where(
        (F.col("pickup_at") >= F.lit(str(start)).cast("timestamp"))
        & (F.col("pickup_at") < F.lit(str(end)).cast("timestamp"))
    )
    valid = in_scope.join(
        F.broadcast(zones.select(F.col("pickup_location_id").alias("PULocationID"))),
        # left_semi: chỉ lọc chuyến có khu vực hợp lệ, không thêm cột nào.
        "PULocationID", "left_semi",
    )
    duration = F.col("tpep_dropoff_datetime").cast("timestamp").cast("long") - F.col("pickup_at").cast("long")
    # Mỗi quy tắc là một điều kiện đúng/sai.
    checks = {
        "duration_missing": duration.isNull(),
        "duration_nonpositive": duration <= 0,
        "duration_over_3h": duration > 10_800,
        "distance_missing": F.col("trip_distance").isNull(),
        "distance_nonpositive": F.col("trip_distance") <= 0,
        "fare_missing": F.col("fare_amount").isNull(),
        "fare_negative": F.col("fare_amount") < 0,
    }
    # Gộp các quy tắc bằng phép HOẶC. coalesce đổi NULL thành False để không làm hỏng phép gộp.
    any_flag = F.lit(False)
    for condition in checks.values():
        any_flag = any_flag | F.coalesce(condition, F.lit(False))
    # Tính tất cả số đếm trong một lần quét dữ liệu.
    return valid.agg(
        F.count("*").alias("scope_rows"),
        F.count(F.when(any_flag, 1)).alias("any_flag"),
        *[F.count(F.when(condition, 1)).alias(name) for name, condition in checks.items()],
    ).first().asDict()


# Vẽ đường lượt đón theo giờ cho 4 khu vực tiêu biểu.
def plot_profiles(patterns):
    import matplotlib.pyplot as plt

    selected = {161, 132, 237, 236}
    examples = [row for row in patterns["top10"] if row["pickup_location_id"] in selected]
    fig, axes = plt.subplots(len(examples), 1, figsize=(9, 2.1 * len(examples) + 0.7),
                             sharex=True, layout="constrained")
    fig.suptitle("Average pickups by hour · selected NYC zones")
    for index, (ax, row) in enumerate(zip(axes, examples, strict=True)):
        ax.plot(range(24), row["weekday_hourly"], label="Weekdays", color="#096a75")
        ax.plot(range(24), row["weekend_hourly"], label="Weekends", color="#a04a21")
        ax.set_title(f"{row['Zone']} ({row['pickup_location_id']})", loc="left", fontsize=10)
        ax.grid(axis="y", alpha=.2)
        if index == 0:
            ax.legend(loc="upper left")
    axes[-1].set(xlabel="New York local hour", xticks=range(0, 24, 2))
    fig.supylabel("Pickups per day")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = args.run_dir.resolve()
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    start = date.fromisoformat(metrics["start"])
    end = date.fromisoformat(metrics["end_exclusive"])
    spark = open_spark()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        zones = read_zones(spark, LOCAL / "raw")
        batch = spark.read.parquet((run / "batch_15m").as_uri())
        patterns = analyze_patterns(batch, zones, start, end)
        quality = audit_trip_fields(spark, zones, LOCAL / "raw", start, end)
        # Hai phần phân tích phải có cùng số chuyến với pipeline đã đối chiếu.
        if patterns["total"] != quality["scope_rows"] or quality["scope_rows"] != metrics["batch_pickups"]:
            raise RuntimeError("Extended EDA population differs from the reconciled batch")
        (run / "extended_eda.json").write_text(
            json.dumps({"patterns": patterns, "quality": quality}, indent=2) + "\n", encoding="utf-8"
        )
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        figure = plot_profiles(patterns)
        figure.savefig(args.figures_dir / "zone_profiles.png", dpi=150)
        plt.close(figure)
        print(f"EXTENDED_EDA_OK {patterns['total']} pickups, {patterns['zone_count']} zones")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

