"""Prepare January TLC pickups and reconcile batch with file streaming."""

# LUỒNG XỬ LÝ CHÍNH
# 1. Đọc chuyến taxi, phân loại dòng hợp lệ và không hợp lệ.
# 2. Ghi dữ liệu sạch thành mỗi ngày một tệp.
# 3. Batch: đếm lượt đón theo khu vực × 15 phút trên toàn bộ dữ liệu.
# 4. Streaming: phát lại từng tệp ngày, tính cùng chỉ số.
# 5. Đối chiếu hai bảng. Có sai lệch thì báo lỗi.

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StructType

REPO = Path(__file__).resolve().parents[2]
LOCAL = REPO / "data" / "day2_tlc"
MONTH_START = date(2025, 1, 1)
MONTH_END = date(2025, 2, 1)
# Ba cột xác định duy nhất một ô "khu vực × 15 phút".
KEYS = ["window_start", "window_end", "pickup_location_id"]
NYC_BOROUGHS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]


# Tạo phiên Spark chạy trên máy local. Múi giờ New York để cửa sổ 15 phút khớp giờ địa phương.
def open_spark(master="local[2]"):
    return (
        SparkSession.builder.appName("day2-nyc-taxi")
        .master(master)
        .config("spark.sql.session.timeZone", "America/New_York")
        # Mặc định là 200 partition, quá nhiều so với dữ liệu nhỏ trên một máy.
        .config("spark.sql.shuffle.partitions", 8)
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


# Đọc bảng tra khu vực, chỉ giữ 5 quận của NYC.
def read_zones(spark, raw_dir):
    zones = (
        spark.read.schema("LocationID INT, Borough STRING, Zone STRING, service_zone STRING")
        .option("header", True)
        .csv((raw_dir / "taxi_zone_lookup.csv").as_uri())
        .where(F.col("Borough").isin(NYC_BOROUGHS))
        .select(F.col("LocationID").alias("pickup_location_id"), "Borough", "Zone")
    )
    # Mã khu vực phải duy nhất. Nếu trùng, phép join sẽ nhân đôi số chuyến.
    if zones.groupBy("pickup_location_id").count().where("count > 1").take(1):
        raise ValueError("Taxi Zone Lookup has duplicate NYC location IDs")
    return zones


# Gắn nhãn từng chuyến: hợp lệ, hoặc lý do bị loại. Chưa xóa dòng nào ở bước này.
def prepare_pickups(spark, raw_dir, zones, start, end):
    source = spark.read.parquet((raw_dir / "yellow_tripdata_2025-01.parquet").as_uri())
    raw = source.select(
        F.col("tpep_pickup_datetime").cast("timestamp").alias("pickup_at"),
        F.col("PULocationID").cast("int").alias("pickup_location_id"),
    )
    # Khoảng thời gian luôn gồm điểm đầu và loại điểm cuối: [start, end).
    in_month = (F.col("pickup_at") >= F.lit(str(MONTH_START)).cast("timestamp")) & (
        F.col("pickup_at") < F.lit(str(MONTH_END)).cast("timestamp")
    )
    in_scope = (F.col("pickup_at") >= F.lit(str(start)).cast("timestamp")) & (
        F.col("pickup_at") < F.lit(str(end)).cast("timestamp")
    )
    classified = (
        raw.join(
            # Broadcast: gửi bảng khu vực nhỏ tới mọi task, tránh shuffle hàng triệu chuyến.
            # Left join giữ lại cả chuyến không tra được khu vực, để đếm được số dòng bị loại.
            F.broadcast(zones.select("pickup_location_id").withColumn("known_zone", F.lit(True))),
            "pickup_location_id",
            "left",
        )
        .withColumn(
            "status",
            # Điều kiện được xét từ trên xuống, mỗi dòng chỉ nhận một nhãn.
            F.when(F.col("pickup_at").isNull(), "missing_pickup_time")
            .when(~in_month, "outside_january")
            .when(~in_scope, "outside_run_day")
            .when(F.col("known_zone").isNull(), "outside_or_unknown_zone")
            .otherwise("accepted"),
        )
        # Kết quả được dùng nhiều lần (đếm chất lượng, ghi tệp) nên giữ lại, khỏi tính lại.
        .persist()
    )
    return source.schema.simpleString(), classified


# Ghi mỗi ngày một tệp Parquet vào inbox. Đây là đầu vào chung của cả batch và streaming.
def publish_daily_files(clean, run_dir):
    staging = run_dir / "daily_partitions"
    inbox = run_dir / "inbox"
    inbox.mkdir()
    (
        clean.withColumn("pickup_date", F.to_date("pickup_at"))
        # Gom các dòng cùng ngày về một partition để mỗi ngày chỉ sinh ra một tệp.
        .repartition("pickup_date")
        .write.partitionBy("pickup_date")
        .parquet(staging.as_uri())
    )
    partitions = sorted(staging.glob("pickup_date=*"))
    if not partitions:
        raise ValueError("No valid pickups in this range")
    for index, partition in enumerate(partitions):
        files = list(partition.glob("*.parquet"))
        if len(files) != 1:
            raise ValueError(f"Expected one Parquet file for {partition.name}, got {len(files)}")
        target = inbox / f"{partition.name.removeprefix('pickup_date=')}.parquet"
        files[0].replace(target)
        # Nguồn tệp của Spark đọc theo thời gian sửa đổi. Gán mỗi ngày một mốc riêng để giữ đúng thứ tự.
        ordered_time = 1_735_689_600 + index * 86_400
        os.utime(target, (ordered_time, ordered_time))
    return inbox, len(partitions)


# Phép tính chung cho batch và streaming: đếm lượt đón theo cửa sổ 15 phút và khu vực.
def count_windows(frame):
    return (
        frame.groupBy(F.window("pickup_at", "15 minutes"), "pickup_location_id")
        .agg(F.count("*").alias("pickup_count"))
        .select(
            F.col("window.start").alias("window_start"),
            F.col("window.end").alias("window_end"),
            "pickup_location_id",
            "pickup_count",
        )
    )


# Phát lại các tệp ngày như một luồng, rồi gộp kết quả các micro-batch.
def stream_pickups(spark, clean, inbox, run_dir):
    snapshots = run_dir / "micro_batches"
    snapshots.mkdir()

    # foreachBatch gọi hàm này một lần cho mỗi micro-batch.
    def save_batch(frame, batch_id):
        # Mỗi micro-batch có thư mục riêng. Nếu chạy lại, kết quả cũ bị ghi đè nên không cộng hai lần.
        target = snapshots / str(batch_id)
        count_windows(frame).write.mode("overwrite").parquet(target.as_uri())
        print(f"STREAM_BATCH {batch_id} written", flush=True)

    query = (
        spark.readStream.schema(clean.schema)
        # Mỗi micro-batch chỉ đọc một tệp, tương ứng một ngày.
        .option("maxFilesPerTrigger", 1)
        .parquet(inbox.as_uri())
        .writeStream.foreachBatch(save_batch)
        # Checkpoint ghi nhớ tệp nào đã xử lý, nhờ đó khởi động lại không bị đọc trùng.
        .option("checkpointLocation", (run_dir / "checkpoint").as_uri())
        # Xử lý hết các tệp đang có rồi dừng.
        .trigger(availableNow=True)
        .start()
    )
    query.awaitTermination()
    # Mỗi micro-batch là một kết quả từng phần. Cộng lại theo khóa để ra bảng cuối.
    batch_paths = sorted(path.as_uri() for path in snapshots.iterdir() if path.is_dir())
    stream = (
        spark.read.parquet(*batch_paths)
        .groupBy(*KEYS)
        .agg(F.sum("pickup_count").alias("pickup_count"))
    )
    stream.write.parquet((run_dir / "stream_15m").as_uri())
    return len(batch_paths)


# Đối chiếu bảng batch và bảng streaming theo từng khóa.
def reconcile(spark, run_dir, raw_accepted):
    batch = spark.read.parquet((run_dir / "batch_15m").as_uri()).withColumnRenamed(
        "pickup_count", "batch_count"
    )
    stream = spark.read.parquet((run_dir / "stream_15m").as_uri()).withColumnRenamed(
        "pickup_count", "stream_count"
    )
    # Full outer join giữ cả khóa chỉ có ở một bên, nên phát hiện được khóa thiếu và khóa thừa.
    joined = batch.join(stream, KEYS, "full_outer")
    # eqNullSafe coi NULL là một giá trị so sánh được. Dấu = thông thường sẽ bỏ sót dòng NULL.
    diff_condition = ~F.col("batch_count").eqNullSafe(F.col("stream_count"))
    differences = joined.where(diff_condition)
    result = joined.agg(
        F.count("batch_count").alias("batch_keys"),
        F.count("stream_count").alias("stream_keys"),
        F.sum("batch_count").alias("batch_pickups"),
        F.sum("stream_count").alias("stream_pickups"),
        F.count(F.when(F.col("stream_count").isNull(), 1)).alias("missing_in_stream"),
        F.count(F.when(F.col("batch_count").isNull(), 1)).alias("extra_in_stream"),
        F.count(F.when(F.col("batch_count") != F.col("stream_count"), 1)).alias("count_mismatches"),
    ).first().asDict()
    # Chỉ đạt khi tổng lượt bằng số dòng sạch và không có khóa nào lệch.
    result["passed"] = (
        result["batch_pickups"] == result["stream_pickups"] == raw_accepted
        and not any(result[key] for key in ("missing_in_stream", "extra_in_stream", "count_mismatches"))
    )
    # Lưu lại các khóa bị lệch để điều tra.
    if not result["passed"]:
        differences.write.parquet((run_dir / "differences").as_uri())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, help="One pickup date in January 2025")
    parser.add_argument("--run-dir", type=Path, required=True, help="New directory for this run")
    args = parser.parse_args()
    if args.date and not MONTH_START <= args.date < MONTH_END:
        parser.error("--date must be in January 2025")
    start = args.date or MONTH_START
    end = start + timedelta(days=1) if args.date else MONTH_END
    run_dir = args.run_dir.resolve()
    # Bắt buộc thư mục mới, tránh trộn checkpoint và kết quả của hai lần chạy.
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = LOCAL / "raw"

    spark = open_spark()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        began = perf_counter()
        zones = read_zones(spark, raw_dir)
        schema, classified = prepare_pickups(spark, raw_dir, zones, start, end)
        # Bước 1: phân loại và đếm số dòng theo từng nhãn.
        quality = {row.status: row["count"] for row in classified.groupBy("status").count().collect()}
        print(f"QUALITY {quality}", flush=True)
        clean_with_zone = classified.where("status = 'accepted'").select("pickup_at", "pickup_location_id")
        # Bước 2: ghi mỗi ngày một tệp.
        inbox, daily_files = publish_daily_files(clean_with_zone, run_dir)
        classified.unpersist()
        prepared_seconds = perf_counter() - began

        clean = spark.read.parquet(inbox.as_uri())
        began = perf_counter()
        # Bước 3: tính bằng batch.
        count_windows(clean).write.parquet((run_dir / "batch_15m").as_uri())
        batch_seconds = perf_counter() - began
        print(f"BATCH_OK in {batch_seconds:.1f}s", flush=True)

        began = perf_counter()
        # Bước 4: tính bằng streaming. Bước 5: đối chiếu hai kết quả.
        micro_batches = stream_pickups(spark, clean, inbox, run_dir)
        stream_seconds = perf_counter() - began
        validation = reconcile(spark, run_dir, quality["accepted"])
        metrics = {
            "start": str(start),
            "end_exclusive": str(end),
            "spark_version": spark.version,
            "source_schema": schema,
            "source_rows": sum(quality.values()),
            "quality": quality,
            "daily_files": daily_files,
            "micro_batches": micro_batches,
            "prepare_seconds": round(prepared_seconds, 2),
            "batch_seconds": round(batch_seconds, 2),
            "stream_seconds": round(stream_seconds, 2),
            **validation,
        }
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"RECONCILIATION {validation}", flush=True)
        if not validation["passed"]:
            raise RuntimeError("Batch and stream disagree, see metrics.json and differences/")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

