"""Bronze, silver and gold tables for January TLC trips.

Bronze keeps every source row. Silver flags problems instead of deleting trips, and sends rows
outside the month or NYC zones to a quarantine table. Gold holds the tables used for analysis.
"""

# BA TẦNG DỮ LIỆU
# - Bronze: giữ nguyên mọi dòng gốc.
# - Silver: chuẩn hóa và gắn cờ chất lượng. Dòng ngoài phạm vi sang bảng cách ly.
# - Gold: bảng tổng hợp sẵn cho phân tích và dự báo.

import argparse
import json
from pathlib import Path

from pyspark.sql import Window, functions as F

from .pipeline import LOCAL, MONTH_END, MONTH_START, open_spark, read_zones

SOURCE = LOCAL / "raw" / "yellow_tripdata_2025-01.parquet"
# Ngưỡng rà soát do bài này chọn: 3 giờ, 100 dặm, 80 dặm/giờ. Vượt ngưỡng chưa chắc là sai.
MAX_HOURS, MAX_MILES, MAX_MPH = 3, 100, 80
# Ngày dùng để thử ghi lại một partition.
REPLAY_DAY = "2025-01-15"
# Tiền dùng kiểu decimal để cộng chính xác. Kiểu double có sai số làm tròn.
MONEY = "decimal(12,2)"


# Tầng bronze: dữ liệu gốc, thêm mã dòng và tên tệp nguồn để truy vết.
def build_bronze(spark):
    # Mã dòng được gán một lần rồi ghi ra tệp, nên các bước sau luôn thấy cùng một giá trị.
    return (
        spark.read.parquet(SOURCE.as_uri())
        .withColumn("row_id", F.monotonically_increasing_id())
        .withColumn("source_file", F.lit(SOURCE.name))
    )


# Chuẩn hóa tên cột, kiểu thời gian và kiểu tiền. Tính thêm thời lượng và ngày đón.
def standardize(bronze):
    seconds = F.col("dropoff_at").cast("long") - F.col("pickup_at").cast("long")
    return (
        bronze.select(
            "row_id", "source_file", F.col("VendorID").alias("vendor_id"),
            F.col("tpep_pickup_datetime").cast("timestamp").alias("pickup_at"),
            F.col("tpep_dropoff_datetime").cast("timestamp").alias("dropoff_at"),
            F.col("PULocationID").alias("pickup_zone"), F.col("DOLocationID").alias("dropoff_zone"),
            F.col("trip_distance").alias("miles"), "payment_type", "passenger_count",
            F.col("fare_amount").cast(MONEY).alias("fare"), F.col("total_amount").cast(MONEY).alias("total"),
        )
        .withColumn("duration_s", seconds)
        .withColumn("pickup_date", F.to_date("pickup_at"))
    )


def pair_reversals(trips):
    """Ghép mỗi dòng âm với một dòng dương của cùng chuyến, có tổng tiền trái dấu."""
    # Các cột xác định "cùng một chuyến và cùng số tiền tuyệt đối".
    trip = ["vendor_id", "pickup_at", "dropoff_at", "pickup_zone", "dropoff_zone", "amount"]
    sign = F.signum("total").cast("int")
    ranked = (
        # Đánh số riêng dòng dương (cước) và dòng âm (hoàn) trong cùng một chuyến.
        trips.withColumn("amount", F.abs("total")).withColumn("sign", sign)
        .withColumn("nth", F.row_number().over(Window.partitionBy(*trip, "sign").orderBy("row_id")))
    )
    # Lần hoàn thứ n khớp với lần thu thứ n. Có cặp khi cả hai dấu cùng mang một số thứ tự.
    pair = Window.partitionBy(*trip, "nth")
    matched = (F.min("sign").over(pair) == -1) & (F.max("sign").over(pair) == 1) & (F.col("sign") != 0)
    return ranked.withColumn("reversal_role", F.when(matched & (F.col("sign") < 0), "refund")
                             .when(matched, "refunded_charge")).drop("amount", "sign", "nth")


# Gắn cờ chất lượng. Một chuyến có thể có nhiều cờ, và không chuyến nào bị xóa.
def add_flags(trips):
    hours = F.col("duration_s") / 3600
    # Mỗi quy tắc: tên cờ và điều kiện.
    rules = {
        "nonpositive_duration": F.col("duration_s") <= 0,
        "long_duration": F.col("duration_s") > MAX_HOURS * 3600,
        "nonpositive_distance": F.col("miles") <= 0,
        "long_distance": F.col("miles") > MAX_MILES,
        "impossible_speed": (F.col("duration_s") > 0) & (F.col("miles") / hours > MAX_MPH),
        "reversal_pair": F.col("reversal_role").isNotNull(),
        "unmatched_negative_total": (F.col("total") < 0) & F.col("reversal_role").isNull(),
        "fare_total_sign_mismatch": (F.col("fare") < 0) & (F.col("total") > 0),
        "missing_passenger_count": F.col("passenger_count").isNull(),
    }
    # Gom tên các cờ đúng thành một mảng. array_compact bỏ các giá trị NULL.
    flags = F.array_compact(F.array(*[F.when(rule, name) for name, rule in rules.items()]))
    # Mỗi mục đích dùng một nhóm cờ riêng: cước sai không ảnh hưởng việc đo quãng đường.
    trip_flags = ["nonpositive_duration", "long_duration", "nonpositive_distance", "long_distance",
                  "impossible_speed", "reversal_pair", "unmatched_negative_total"]
    money_flags = ["reversal_pair", "unmatched_negative_total", "fare_total_sign_mismatch"]

    # Đúng khi chuyến không có cờ nào trong danh sách.
    def none_of(names):
        return ~F.arrays_overlap("flags", F.array(*map(F.lit, names)))

    return list(rules), (
        trips.withColumn("flags", flags)
        .withColumn("use_for_travel", none_of(trip_flags))
        .withColumn("use_for_fare", none_of(money_flags))
    )


# Tách chuyến trong phạm vi (silver) và ngoài phạm vi (cách ly, kèm lý do).
def split_scope(spark, flagged, raw_dir):
    known = read_zones(spark, raw_dir).select(F.col("pickup_location_id").alias("pickup_zone"), F.lit(True).alias("known"))
    in_month = (F.col("pickup_at") >= F.lit(str(MONTH_START)).cast("timestamp")) & (
        F.col("pickup_at") < F.lit(str(MONTH_END)).cast("timestamp"))
    marked = flagged.join(F.broadcast(known), "pickup_zone", "left").withColumn(
        "reject_reason", F.when(F.col("pickup_at").isNull() | ~in_month, "outside_january")
        .when(F.col("known").isNull(), "outside_or_unknown_zone"),
    ).drop("known")
    return marked.where("reject_reason IS NULL").drop("reject_reason"), marked.where("reject_reason IS NOT NULL")


# Ghi dữ liệu chia thư mục theo ngày. Truy vấn một ngày chỉ phải đọc một thư mục.
def write_days(frame, path, dynamic=False):
    writer = frame.repartition("pickup_date").write.mode("overwrite").partitionBy("pickup_date")
    # dynamic: chỉ thay các ngày có trong dữ liệu ghi. Mặc định sẽ xóa toàn bộ bảng cũ.
    if dynamic:
        writer = writer.option("partitionOverwriteMode", "dynamic")
    writer.parquet(path.as_uri())


# Gold 1: mỗi ngày × khu đón × khu trả một dòng.
def build_od_daily(silver):
    travel = F.col("use_for_travel")
    return silver.groupBy("pickup_date", "pickup_zone", "dropoff_zone").agg(
        # Số lượt đón tính mọi chuyến. Thời gian, quãng đường và tiền chỉ tính chuyến dùng được.
        F.count("*").alias("pickups"), F.count(F.when(travel, 1)).alias("travel_trips"),
        F.percentile_approx(F.when(travel, F.col("duration_s") / 60), .5).alias("median_minutes"),
        F.percentile_approx(F.when(travel, F.col("miles")), .5).alias("median_miles"),
        F.sum(F.when(F.col("use_for_fare"), F.col("total"))).alias("clean_revenue"),
    )


def build_zone_hour(spark, silver, zones):
    """Gold 2: đủ mọi khu vực × giờ, ghi rõ số 0. Đây là dạng đầu vào mà mô hình dự báo cần."""
    hours = spark.sql(
        f"SELECT explode(sequence(timestamp'{MONTH_START}', timestamp'{MONTH_END}' - INTERVAL 1 HOUR, INTERVAL 1 HOUR)) AS hour"
    )
    counts = silver.groupBy("pickup_zone", F.date_trunc("hour", "pickup_at").alias("hour")).agg(F.count("*").alias("pickups"))
    # Tạo đủ mọi cặp khu vực × giờ, rồi điền 0 cho giờ không có chuyến.
    grid = zones.select(F.col("pickup_location_id").alias("pickup_zone")).crossJoin(hours)
    return grid.join(counts, ["pickup_zone", "hour"], "left").fillna(0, ["pickups"])


# Số dòng và tổng tiền, dùng để kiểm tra không thất thoát giữa các tầng.
def totals(frame, money="total"):
    row = frame.agg(F.count("*").alias("rows"), F.sum(F.col(money).cast(MONEY)).alias("money")).first()
    return {"rows": row["rows"], "money": str(row["money"] or 0)}


# Biểu đồ số chuyến theo từng cờ chất lượng.
def figures(report):
    import matplotlib.pyplot as plt

    flags = sorted(report["flag_counts"].items(), key=lambda item: item[1])
    figure, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    values = [value for _, value in flags]
    ax.barh([name.replace("_", " ") for name, _ in flags], values, color="#096a75", height=.62)
    for y, value in enumerate(values):
        ax.text(value + max(values) * .01, y, f"{value:,} ({value / report['silver']['rows']:.2%})", va="center", fontsize=9)
    ax.set_xlim(0, max(values) * 1.22)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_title("Quality flags on silver trips (a trip can carry several)", loc="left", fontsize=11)
    return {"quality_flags": figure}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--figures-dir", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    spark = open_spark()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        zones = read_zones(spark, LOCAL / "raw")
        source_rows = spark.read.parquet(SOURCE.as_uri()).count()
        # --- Tầng bronze ---
        build_bronze(spark).write.parquet((run / "bronze").as_uri())
        bronze = spark.read.parquet((run / "bronze").as_uri())

        # --- Tầng silver: chuẩn hóa -> ghép cặp hoàn cước -> gắn cờ -> tách phạm vi ---
        # Ghép cặp trước khi tách phạm vi để không bỏ sót dòng đối ứng.
        names, flagged = add_flags(pair_reversals(standardize(bronze)))
        accepted, rejected = split_scope(spark, flagged, LOCAL / "raw")
        write_days(accepted, run / "silver")
        rejected.coalesce(1).write.parquet((run / "quarantine").as_uri())
        silver = spark.read.parquet((run / "silver").as_uri())
        quarantine = spark.read.parquet((run / "quarantine").as_uri())

        # Ghi lại một ngày phải thay đúng ngày đó và giữ nguyên 30 ngày còn lại.
        before = totals(silver)
        write_days(accepted.where(F.col("pickup_date") == REPLAY_DAY), run / "silver", dynamic=True)
        # Spark nhớ danh sách tệp cũ. Phải làm mới sau khi ghi đè.
        spark.catalog.refreshByPath((run / "silver").as_uri())
        silver = spark.read.parquet((run / "silver").as_uri())

        # --- Tầng gold ---
        build_od_daily(silver).coalesce(1).write.parquet((run / "gold_od_daily").as_uri())
        build_zone_hour(spark, silver, zones).coalesce(1).write.parquet((run / "gold_zone_hour").as_uri())
        od = spark.read.parquet((run / "gold_od_daily").as_uri())
        zone_hour = spark.read.parquet((run / "gold_zone_hour").as_uri())
        # Lấy plan của truy vấn một ngày để chứng minh Spark bỏ qua các ngày khác (partition pruning).
        pruned = silver.where(F.col("pickup_date") == REPLAY_DAY)
        plan = pruned._jdf.queryExecution().executedPlan().toString()

        # Gom cả hai bảng để đếm đủ các cặp cước và hoàn cước.
        everything = silver.select("total", "reversal_role").unionByName(quarantine.select("total", "reversal_role"))
        roles = {r.reversal_role: (r["n"], r["money"]) for r in everything.where("reversal_role IS NOT NULL")
                 .groupBy("reversal_role").agg(F.count("*").alias("n"), F.sum("total").alias("money")).collect()}
        report = {
            "source_rows": source_rows, "bronze": totals(bronze, "total_amount"), "silver": totals(silver),
            "silver_before_replay": before, "quarantine": totals(quarantine),
            "quarantine_reasons": {r.reject_reason: r["count"] for r in quarantine.groupBy("reject_reason").count().collect()},
            "flag_counts": silver.agg(*[F.count(F.when(F.array_contains("flags", n), 1)).alias(n) for n in names]).first().asDict(),
            "usable": silver.agg(F.count(F.when(F.col("use_for_travel"), 1)).alias("travel"),
                                 F.count(F.when(F.col("use_for_fare"), 1)).alias("fare")).first().asDict(),
            "reversal_rows": {role: value[0] for role, value in roles.items()},
            "reversal_net_money": str(sum(value[1] for value in roles.values())),
            "sign_mismatch_by_payment_type": {str(r.payment_type): r["count"] for r in silver.where(
                F.array_contains("flags", "fare_total_sign_mismatch")).groupBy("payment_type").count().collect()},
            "gold_od_rows": od.count(), "gold_od_pickups": od.agg(F.sum("pickups")).first()[0],
            "zone_hour": zone_hour.agg(F.count("*").alias("rows"), F.sum("pickups").alias("pickups"),
                                       F.avg((F.col("pickups") == 0).cast("int")).alias("zero_share")).first().asDict(),
            "partition_filter": next((line.strip() for line in plan.splitlines() if "PartitionFilters" in line), ""),
            "replay_day": REPLAY_DAY,
            "top_routes": [r.asDict() for r in od.groupBy("pickup_zone", "dropoff_zone").agg(F.sum("pickups").alias("pickups"))
                           .join(F.broadcast(zones.select(F.col("pickup_location_id").alias("pickup_zone"), F.col("Zone").alias("from"))), "pickup_zone")
                           .join(F.broadcast(zones.select(F.col("pickup_location_id").alias("dropoff_zone"), F.col("Zone").alias("to"))), "dropoff_zone", "left")
                           .orderBy(F.desc("pickups"), "pickup_zone", "dropoff_zone").limit(5).collect()],
        }
        from decimal import Decimal
        # Bảy kiểm tra bắt buộc: không mất dòng, không mất tiền, ghi lại không đổi kết quả, gold khớp silver.
        checks = {
            "bronze_keeps_all_rows": report["bronze"]["rows"] == source_rows,
            "no_row_lost": report["silver"]["rows"] + report["quarantine"]["rows"] == source_rows,
            "no_money_lost": Decimal(report["silver"]["money"]) + Decimal(report["quarantine"]["money"]) == Decimal(report["bronze"]["money"]),
            "replay_is_idempotent": report["silver"] == before,
            "refunds_match_charges": len(set(report["reversal_rows"].values())) == 1 and Decimal(report["reversal_net_money"]) == 0,
            "gold_od_matches_silver": report["gold_od_pickups"] == report["silver"]["rows"],
            "gold_hour_matches_silver": report["zone_hour"]["pickups"] == report["silver"]["rows"],
        }
        report["checks"] = checks
        (run / "layers.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=1), flush=True)
        if not all(checks.values()):
            raise RuntimeError(f"Layer checks failed: {[name for name, ok in checks.items() if not ok]}")
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in figures(report).items():
            figure.savefig(args.figures_dir / f"{name}.png", dpi=150)
            plt.close(figure)
        print("LAYERS_OK", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
