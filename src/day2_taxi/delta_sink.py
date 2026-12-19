"""Write the late-arrival stream to Delta Lake and test upserts, recovery and time travel."""

# BÀI THỰC HÀNH DELTA LAKE (nối tiếp late_data.py)
# 1. MERGE: cập nhật thẳng từng ô khu vực × 15 phút khi có số đếm mới.
# 2. Sập giữa chừng: dữ liệu đã ghi nhưng checkpoint chưa kịp lưu, nên Spark chạy lại batch đó.
#    So ba cách ghi: MERGE, append thường, append có mã giao dịch.
# 3. Time travel: đọc lại bảng ở phiên bản cũ.
# 4. Ràng buộc: một dòng sai thì cả lần ghi bị từ chối.
# 5. Xóa nhầm rồi khôi phục bằng RESTORE.
# 6. OPTIMIZE: gộp các tệp nhỏ.

import argparse
import json
import shutil
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

from pyspark.errors import StreamingQueryException
from pyspark.sql import SparkSession, functions as F

from .late_data import DAY, add_arrivals, expected_loss, publish_by_arrival
from .pipeline import KEYS, LOCAL, count_windows, prepare_pickups, read_zones

# Delta gồm phần Python (gói delta-spark) và hai tệp jar chạy trong JVM. Ba phần phải cùng phiên bản.
# Delta 3.3 dành cho Spark 3.5.
DELTA_VERSION = "3.3.2"
JARS = [LOCAL / "jars" / name for name in (f"delta-spark_2.12-{DELTA_VERSION}.jar", f"delta-storage-{DELTA_VERSION}.jar")]
WATERMARK_MINUTES = 180
CRASH_BATCH = 20
# Phép thử append chỉ cần vài tệp đầu.
SMALL_FILES, SMALL_CRASH_BATCH = 6, 3
CONSTRAINT = "positive_count"


def open_delta_spark():
    missing = [str(path) for path in JARS if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Delta jars, see README: {missing}")
    spark = (
        SparkSession.builder.master("local[2]").appName("day2-taxi-delta")
        .config("spark.jars", ",".join(path.as_uri() for path in JARS))
        # Hai dòng này bật cú pháp SQL và catalog của Delta.
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.sql.shuffle.partitions", 2)
        # Nhật ký của bảng rất nhỏ, không cần chia 50 phần như mặc định.
        .config("spark.databricks.delta.snapshotPartitions", 2)
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# Tạm tắt nhật ký lỗi của Spark khi lỗi đó là cố ý, để màn hình không bị ngập trong stack trace.
@contextmanager
def expected_failure(spark, message):
    print(f"EXPECTED FAILURE: {message}", flush=True)
    spark.sparkContext.setLogLevel("OFF")
    try:
        yield
    finally:
        spark.sparkContext.setLogLevel("ERROR")


# Chạy luồng và cố ý làm sập một lần, NGAY SAU khi ghi xong crash_batch nhưng TRƯỚC khi Spark lưu checkpoint.
# Đây là thời điểm khó nhất: khi chạy lại, Spark không biết batch này đã được ghi.
def run_with_crash(spark, build_query, write_batch, checkpoint, crash_batch):
    writes = []
    crashed = False

    def save_batch(frame, batch_id):
        nonlocal crashed
        write_batch(frame, batch_id)
        writes.append(batch_id)
        if batch_id == crash_batch and not crashed:
            crashed = True
            raise RuntimeError("Simulated crash after the write")

    def start():
        build_query().foreachBatch(save_batch).option("checkpointLocation", checkpoint.as_uri()).trigger(
            availableNow=True).start().awaitTermination()

    with expected_failure(spark, f"crash after writing batch {crash_batch}"):
        try:
            start()
        except StreamingQueryException:
            # Lỗi xảy ra trước điểm sập đã định là lỗi thật, phải báo ra.
            if not crashed:
                raise
    if not crashed:
        raise RuntimeError("The stream stopped before the simulated crash")
    # Lần chạy thứ hai dùng cùng checkpoint nên tiếp tục từ đúng batch bị dở.
    start()
    return writes


# Phần 1 và 2a: đưa kết quả streaming vào bảng Delta bằng MERGE.
def stream_merge(spark, schema, inbox, lane):
    from delta.tables import DeltaTable

    table_uri = (lane / "table").as_uri()
    source = (
        spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(inbox.as_uri())
        .withWatermark("pickup_at", f"{WATERMARK_MINUTES} minutes")
    )
    counts = count_windows(source)
    # Tạo bảng rỗng đúng cấu trúc cột để MERGE có đích ngay từ batch đầu.
    count_windows(spark.read.parquet(inbox.as_uri())).limit(0).write.format("delta").save(table_uri)
    same_cell = " AND ".join(f"t.{key} = s.{key}" for key in KEYS)

    def upsert(frame, batch_id):
        # MERGE đọc nguồn nhiều lần, nên giữ lại để không tính lại phần streaming.
        frame = frame.persist()
        try:
            # Ô đã có thì thay số đếm, ô mới thì thêm. Số đếm là tổng tích lũy nên ghi lại hai lần vẫn đúng.
            (
                DeltaTable.forPath(spark, table_uri).alias("t").merge(frame.alias("s"), same_cell)
                .whenMatchedUpdateAll().whenNotMatchedInsertAll().execute()
            )
        finally:
            frame.unpersist()

    writes = run_with_crash(
        spark, lambda: counts.writeStream.outputMode("update"), upsert, lane / "checkpoint", CRASH_BATCH)
    return table_uri, writes


# Phần 2b: ghi nối từng chuyến. Không có khóa để MERGE nên dễ bị ghi trùng khi chạy lại.
def stream_append(spark, schema, inbox, lane, use_transaction_id):
    table_uri = (lane / "table").as_uri()

    def append(frame, batch_id):
        writer = frame.write.format("delta").mode("append")
        if use_transaction_id:
            # Delta nhớ batch_id lớn nhất đã ghi của ứng dụng này và bỏ qua nếu gặp lại.
            writer = writer.option("txnAppId", "day2-late-taxi").option("txnVersion", batch_id)
        writer.save(table_uri)

    run_with_crash(
        spark, lambda: spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(inbox.as_uri()).writeStream,
        append, lane / "checkpoint", SMALL_CRASH_BATCH)
    table = spark.read.format("delta").load(table_uri)
    rows, trips = table.count(), table.select("trip_id").distinct().count()
    return {"rows": rows, "distinct_trips": trips, "duplicates": rows - trips}


def differences(left, right):
    return left.exceptAll(right).count() + right.exceptAll(left).count()


# Phần 6: append mỗi batch sinh thêm tệp nhỏ. OPTIMIZE gộp lại, nội dung không đổi.
def compact(spark, table_dir):
    from delta.tables import DeltaTable

    table = DeltaTable.forPath(spark, table_dir.as_uri())
    version = table.history(1).first()["version"]
    files_before = table.detail().first()["numFiles"]
    table.optimize().executeCompaction()
    before = spark.read.format("delta").option("versionAsOf", version).load(table_dir.as_uri())
    return {
        "files_before": files_before, "files_after": table.detail().first()["numFiles"],
        "unchanged": differences(before, table.toDF()) == 0,
    }


# Phần 3 đến 5: các khả năng mà thư mục Parquet thường không có.
def explore_table(spark, table_dir):
    from delta.tables import DeltaTable

    table_uri = table_dir.as_uri()
    table = DeltaTable.forPath(spark, table_uri)

    def version():
        return table.history(1).first()["version"]

    def at(number):
        return spark.read.format("delta").option("versionAsOf", number).load(table_uri)

    def live_files():
        return table.detail().first()["numFiles"]

    # 3. Mỗi lần ghi tạo một phiên bản. Đọc lại bảng ở đầu, giữa và cuối luồng.
    merges = [row["version"] for row in table.history().where("operation = 'MERGE'").orderBy("version").collect()]
    travel = [
        {"version": number, "pickups": at(number).agg(F.sum("pickup_count")).first()[0] or 0}
        for number in (merges[0], merges[len(merges) // 2], merges[-1])
    ]

    # 4. Thêm quy tắc số đếm phải dương, rồi thử ghi một dòng đúng và một dòng sai cùng lúc.
    spark.sql(f"ALTER TABLE delta.`{table_uri}` ADD CONSTRAINT {CONSTRAINT} CHECK (pickup_count > 0)")
    good_version, good = version(), at(version())
    bad = spark.sql("""
        SELECT timestamp'2025-01-16 00:00:00' AS window_start, timestamp'2025-01-16 00:15:00' AS window_end,
               pickup_location_id, pickup_count
        FROM VALUES (161, 5L), (162, -5L) AS t(pickup_location_id, pickup_count)""")
    rejected = False
    with expected_failure(spark, "write that breaks the positive_count rule"):
        try:
            bad.write.format("delta").mode("append").save(table_uri)
        except Exception as error:
            if CONSTRAINT not in str(error):
                raise
            rejected = True
    unchanged_after_reject = version() == good_version and differences(good, table.toDF()) == 0

    # 5. Xóa nhầm một khu vực rồi quay về phiên bản trước đó.
    rows_before = table.toDF().count()
    table.delete("pickup_location_id = 161")
    rows_deleted = rows_before - table.toDF().count()
    table.restoreToVersion(good_version)
    restored = differences(good, table.toDF()) == 0

    # Mỗi lần MERGE ghi tệp mới rồi bỏ tham chiếu tới tệp cũ. Tệp cũ vẫn nằm trên đĩa để time travel.
    # VACUUM sẽ xóa chúng (mặc định sau 7 ngày), sau đó không đọc lại được các phiên bản đó nữa.
    # Bài này không chạy VACUUM.
    files_on_disk = sum(1 for _ in table_dir.glob("*.parquet"))
    return {
        "merge_versions": len(merges), "time_travel": travel, "bad_write_rejected": rejected,
        "unchanged_after_reject": unchanged_after_reject, "rows_deleted_by_mistake": rows_deleted,
        "restored": restored, "live_files": live_files(), "files_on_disk": files_on_disk,
        "operations": [
            {"version": row["version"], "operation": row["operation"]}
            for row in table.history().orderBy("version").collect()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="New directory for this run")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    spark = open_delta_spark()
    try:
        run.mkdir(parents=True, exist_ok=False)
        # Chuẩn bị giống late_data.py: cùng một ngày, cùng giờ đến giả lập.
        zones = read_zones(spark, LOCAL / "raw")
        _, classified = prepare_pickups(spark, LOCAL / "raw", zones, DAY, DAY + timedelta(days=1))
        clean = classified.where("status = 'accepted'").select("pickup_at", "pickup_location_id")
        add_arrivals(clean).write.parquet((run / "events").as_uri())
        classified.unpersist()
        events = spark.read.parquet((run / "events").as_uri())
        inbox, slots = publish_by_arrival(events, run)
        schema = events.drop("slot").schema
        batch = count_windows(events).persist()

        table_uri, writes = stream_merge(spark, schema, inbox, run / "merge")
        final = spark.read.format("delta").load(table_uri)
        result = final.agg(F.count("*").alias("cells"), F.sum("pickup_count").alias("pickups")).first().asDict()
        result["duplicate_cells"] = result["cells"] - final.select(*KEYS).distinct().count()
        result["batch_pickups"] = batch.agg(F.sum("pickup_count")).first()[0]
        result["expected_late_loss"] = expected_loss(spark, events, slots, WATERMARK_MINUTES)
        result["crash_batch_writes"] = writes.count(CRASH_BATCH)
        print("MERGE", result, flush=True)

        small_inbox = run / "small_inbox"
        small_inbox.mkdir()
        for path in sorted(inbox.glob("*.parquet"))[:SMALL_FILES]:
            shutil.copy2(path, small_inbox / path.name)  # copy2 giữ thời gian sửa đổi, tức là giữ thứ tự đọc
        crashed_file = small_inbox / f"{SMALL_CRASH_BATCH:04}.parquet"
        rows_in_crashed_batch = spark.read.parquet(crashed_file.as_uri()).count()
        appends = {
            "plain": stream_append(spark, schema, small_inbox, run / "append_plain", False),
            "with_transaction_id": stream_append(spark, schema, small_inbox, run / "append_txn", True),
            "rows_in_crashed_batch": rows_in_crashed_batch,
        }
        print("APPEND", appends, flush=True)
        features = explore_table(spark, run / "merge/table")
        features["optimize"] = compact(spark, run / "append_txn/table")
        print("TABLE", {key: value for key, value in features.items() if key != "operations"}, flush=True)

        pickups = [item["pickups"] for item in features["time_travel"]]
        checks = {
            # Batch bị sập được ghi hai lần nhưng kết quả vẫn đúng.
            "crashed_batch_was_replayed": result["crash_batch_writes"] == 2,
            "merge_has_no_duplicates": result["duplicate_cells"] == 0,
            "merge_matches_watermark_rule": result["batch_pickups"] - result["pickups"] == result["expected_late_loss"],
            "plain_append_duplicates_batch": appends["plain"]["duplicates"] == rows_in_crashed_batch > 0,
            "transaction_id_prevents_duplicates": appends["with_transaction_id"]["duplicates"] == 0
            and appends["with_transaction_id"]["distinct_trips"] == appends["plain"]["distinct_trips"],
            "time_travel_reads_old_versions": pickups[0] < pickups[1] < pickups[2] == result["pickups"],
            "bad_write_fully_rejected": features["bad_write_rejected"] and features["unchanged_after_reject"],
            "restore_recovers_delete": features["rows_deleted_by_mistake"] > 0 and features["restored"],
            "optimize_merges_small_files": features["optimize"]["unchanged"]
            and features["optimize"]["files_after"] < features["optimize"]["files_before"],
        }
        report = {"delta_version": DELTA_VERSION, "spark_version": spark.version, "merge": result,
                  "append": appends, "table": features, "checks": checks}
        (run / "delta.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("CHECKS", checks, flush=True)
        if not all(checks.values()):
            raise RuntimeError("Delta checks failed, see delta.json")
        print("DELTA_OK", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
