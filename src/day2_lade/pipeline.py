"""Run batch, stateful replay, checkpoint recovery and reconciliation for LaDe-D."""

# LUỒNG XỬ LÝ CHÍNH
# - pilot : chạy một ngày, gồm luồng thường và luồng có lỗi. Luồng lỗi dừng giữa chừng.
# - resume: mở tiến trình mới, chạy tiếp luồng lỗi từ checkpoint.
# - full  : chạy toàn bộ dữ liệu Jilin.
# Mọi chế độ đều đối chiếu kết quả streaming với batch.

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from pyspark.sql import SparkSession, Window, functions as F

from .data import CLOCK, KEY, LOCAL, ORDER_COLUMNS, RAW, REFERENCE_YEAR, clean_source, choose_scope, daily_panel, date_label, scope_orders
from .state import EVENT, transition_stream


# Tạo phiên Spark local. Tắt AQE để số partition cố định, kết quả dễ lặp lại.
def open_spark():
    spark = (
        SparkSession.builder.master("local[2]").appName("day2-lade-jilin")
        .config("spark.sql.session.timeZone", CLOCK)
        .config("spark.sql.shuffle.partitions", 4)
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.ui.enabled", "false").getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# Tách mỗi đơn thành tối đa hai sự kiện: đã nhận và đã giao.
def event_rows(orders):
    accepted = orders.select(*KEY, "region_id", F.lit("accepted").alias("kind"), F.col("accepted_s").alias("event_s"))
    delivered = orders.where("delivered_s IS NOT NULL").select(
        *KEY, "region_id", F.lit("delivered").alias("kind"), F.col("delivered_s").alias("event_s")
    )
    return accepted.unionByName(delivered)


# Sắp các sự kiện theo thứ tự đến giả lập và chia thành tệp, mỗi tệp là một micro-batch.
# Nếu có fault_orders: cố ý tạo sự kiện trùng và sự kiện đến sai thứ tự.
def make_replay(events, target, fault_orders=None):
    # seq là thứ tự đến giả lập, luôn giống nhau giữa các lần chạy. event_s vẫn là giờ xảy ra thật.
    original = events.withColumn("priority", F.lit(4))
    if fault_orders:
        # Đơn a gửi "đã nhận" hai lần. Đơn b gửi "đã giao" hai lần, trước cả "đã nhận".
        a, b = fault_orders
        selected = events.where(F.col("order_id").isin(a, b))
        first = selected.where(
            ((F.col("order_id") == a) & (F.col("kind") == "accepted"))
            | ((F.col("order_id") == b) & (F.col("kind") == "delivered"))
        )
        other = selected.join(first.select(*KEY, "kind"), KEY + ["kind"], "left_anti")
        original = (
            original.where(~F.col("order_id").isin(a, b))
            .unionByName(first.withColumn("priority", F.lit(0)))
            .unionByName(first.withColumn("priority", F.lit(1)))
            .unionByName(other.withColumn("priority", F.lit(2)))
        )
    # priority nhỏ thì đến trước. Các sự kiện còn lại đến theo đúng giờ xảy ra.
    chronology = Window.orderBy("priority", "event_s", "city", "order_id", "kind")
    replay = original.withColumn("seq", F.row_number().over(chronology).cast("long"))
    if fault_orders:
        replay = replay.withColumn(
            # Luồng lỗi: 3 tệp, tệp đầu chạy trước khi dừng, hai tệp sau dành cho lần khôi phục.
            "part", F.when(F.col("priority") == 0, 0).when(F.col("priority") == 1, 1).otherwise(2)
        )
    else:
        # Luồng thường: mỗi tệp 10.000 sự kiện.
        replay = replay.withColumn("part", F.floor((F.col("seq") - 1) / 10000))
    staging = target / "partitioned"
    ready = target / "ready"
    ready.mkdir(parents=True)
    replay.drop("priority").repartition("part").write.partitionBy("part").parquet(staging.as_uri())
    for partition in staging.glob("part=*"):
        part = int(partition.name.removeprefix("part="))
        files = list(partition.glob("*.parquet"))
        if len(files) != 1:
            raise RuntimeError(f"Expected one file for replay part {part}")
        destination = ready / f"{part:04}.parquet"
        files[0].replace(destination)
        # Spark đọc tệp theo thời gian sửa đổi, nên gán mốc tăng dần để giữ thứ tự.
        mtime = 1_700_000_000 + part * 60
        os.utime(destination, (mtime, mtime))


# Các tệp đã chuẩn bị nhưng chưa đưa vào luồng.
def all_files(lane):
    return sorted((lane / "ready").glob("*.parquet"))


# Chuyển tệp vào inbox, tương đương dữ liệu mới vừa đến.
def publish(lane, files):
    inbox = lane / "inbox"
    inbox.mkdir(exist_ok=True)
    for path in files:
        destination = inbox / path.name
        if destination.exists():
            raise FileExistsError(destination)
        path.replace(destination)


# Chạy streaming trên inbox cho đến hết tệp đang có.
def run_stream(spark, lane):
    output = lane / "receipts"
    output.mkdir(exist_ok=True)

    def save_batch(frame, batch_id):
        target = output / str(batch_id)
        # Batch đã ghi xong thì không ghi lại. Vẫn gọi count() để Spark tính và cập nhật trạng thái.
        if (target / "_SUCCESS").is_file():
            frame.count()
        else:
            frame.write.mode("overwrite").parquet(target.as_uri())
        print(f"Committed {lane.name} batch {batch_id}", flush=True)

    started = perf_counter()
    frame = spark.readStream.schema(EVENT).option("maxFilesPerTrigger", 1).parquet((lane / "inbox").as_uri())
    query = (
        # outputMode update: chỉ xuất các dòng vừa thay đổi.
        transition_stream(frame).writeStream.outputMode("update").foreachBatch(save_batch)
        # Checkpoint lưu vị trí đọc và trạng thái từng đơn, là cơ sở để khôi phục sau khi dừng.
        .option("checkpointLocation", (lane / "checkpoint").as_uri())
        .trigger(availableNow=True).start()
    )
    query.awaitTermination()
    return {
        "seconds": round(perf_counter() - started, 2),
        "progress": [{"batch_id": int(p["batchId"]), "input_rows": int(p["numInputRows"])} for p in query.recentProgress],
    }


# Đọc nhật ký sự kiện của các batch đã ghi hoàn tất.
def receipts(spark, lane):
    paths = [path.parent.as_uri() for path in sorted((lane / "receipts").glob("*/_SUCCESS"))]
    if not paths:
        raise RuntimeError(f"No receipts committed for {lane.name}")
    return spark.read.parquet(*paths)


# Đối chiếu streaming với batch ở hai mức: từng đơn và từng ô khu vực × 15 phút.
def reconcile(spark, run, lane, time_range, expected_duplicates=0, expected_buffered=0):
    start, end = time_range
    stream_log = receipts(spark, lane).persist()
    try:
        # Trạng thái cuối của một đơn là dòng có seq lớn nhất.
        latest = Window.partitionBy(*KEY).orderBy(F.desc("seq"))
        actual = (
            stream_log.withColumn("version", F.row_number().over(latest)).where("version = 1")
            .withColumn("duration_s", F.col("delivered_s") - F.col("accepted_s"))
            .select(*ORDER_COLUMNS)
        )
        batch_orders = spark.read.parquet((run / "batch_orders").as_uri()).select(*ORDER_COLUMNS)
        batch_panel = spark.read.parquet((run / "batch_region_15m").as_uri())
        stream_panel = daily_panel(spark, actual, start, end)
        actual.write.parquet((lane / "orders").as_uri())
        stream_panel.write.parquet((lane / "region_15m").as_uri())
        actual = spark.read.parquet((lane / "orders").as_uri()).select(*ORDER_COLUMNS)
        stream_panel = spark.read.parquet((lane / "region_15m").as_uri()).select(*batch_panel.columns)
        # exceptAll theo cả hai chiều: bắt được dòng thiếu, dòng thừa và dòng sai giá trị.
        d_orders = batch_orders.exceptAll(actual).count() + actual.exceptAll(batch_orders).count()
        d_cells = batch_panel.exceptAll(stream_panel).count() + stream_panel.exceptAll(batch_panel).count()
        # Đếm sự kiện theo kết luận: applied, duplicate, buffered, conflict.
        row_stats = {row.outcome: row["count"] for row in stream_log.groupBy("outcome").count().collect()}
        received = sum(row_stats.values())
        unique_seq = stream_log.select("seq").distinct().count()
        expected = batch_orders.agg(F.count("*").alias("orders"), F.count("delivered_s").alias("delivered")).first()
        region_stats = batch_panel.agg(
            F.count("*").alias("cells"), F.sum("accepted").alias("accepted_in_range"),
            F.sum("delivered").alias("delivered_in_range"), F.max("in_transit").alias("peak_region_in_transit"),
        ).first().asDict()
        # Đạt khi không lệch dòng nào, nhận đủ sự kiện, và số lỗi cố ý đúng như đã chèn.
        passed = (
            d_orders == d_cells == 0 and received == unique_seq == expected.orders + expected.delivered + expected_duplicates
            and row_stats.get("duplicate", 0) == expected_duplicates
            and row_stats.get("buffered", 0) == expected_buffered and row_stats.get("conflict", 0) == 0
        )
        result = {
            "orders": expected.orders, "delivered_orders": expected.delivered, **region_stats,
            "order_row_differences": d_orders, "cell_row_differences": d_cells,
            "event_receipts": received, "outcomes": row_stats, "passed": passed,
        }
        write_json(lane / "comparison.json", result)
        print(f"{lane.name}: {result}", flush=True)
        if not passed:
            raise RuntimeError("Batch and streaming reconciliation failed")
        return result
    finally:
        stream_log.unpersist()


# Chuẩn bị chung: làm sạch, ghi kết quả batch làm chuẩn, tạo tệp phát lại cho streaming.
def prepare(spark, run, pilot):
    raw, classified = clean_source(spark)
    classified = classified.persist()
    counts = {row.decision: row["count"] for row in classified.groupBy("decision").count().collect()}
    source_rows = raw.count()
    retained = classified.where("decision = 'retained'").drop("decision", "versions")
    start, end = choose_scope(retained, pilot)
    scope = scope_orders(retained, start, end).persist()
    try:
        scope.write.parquet((run / "batch_orders").as_uri())
        classified.where("decision != 'retained'").write.parquet((run / "rejected_orders").as_uri())
        daily_panel(spark, scope, start, end, count_intervals=True).write.parquet((run / "batch_region_15m").as_uri())
        # carry_in: đơn nhận từ trước khoảng chạy. tail_open: đơn còn đang giao khi kết thúc.
        batch_end = scope.agg(
            F.count(F.when(F.col("accepted_s") < start, 1)).alias("carry_in"),
            F.count(F.when(F.col("delivered_s").isNull(), 1)).alias("tail_open"),
        ).first().asDict()
        meta = {
            "start_s": start, "end_s": end, "first_day": date_label(start), "last_day": date_label(end - 1),
            "reference_year": REFERENCE_YEAR, "raw_rows": source_rows, "projected_duplicate_rows": source_rows - sum(counts.values()),
            "classification": counts, **batch_end,
        }
        events = event_rows(scope)
        make_replay(events, run / "normal")
        if pilot:
            # Chọn 2 đơn đã giao xong để chèn lỗi.
            donors = scope.where("status = 'delivered'").orderBy("order_id").select("order_id").take(2)
            if len(donors) != 2:
                raise RuntimeError("Pilot needs two completed orders to perturb")
            meta["fault_orders"] = [row.order_id for row in donors]
            make_replay(events, run / "perturbed", meta["fault_orders"])
        write_json(run / "scope.json", meta)
        return meta
    finally:
        scope.unpersist()
        classified.unpersist()


# Luồng lỗi, phần 1: chỉ chạy tệp đầu rồi dừng, ghi lại trạng thái và mã tiến trình.
def trial_pilot(spark, run, meta):
    lane = run / "perturbed"
    publish(lane, all_files(lane)[:1])
    first = run_stream(spark, lane)
    a, b = meta["fault_orders"]
    first_states = {row.order_id: row.status for row in receipts(spark, lane).select("order_id", "status").collect()}
    # Trước khi dừng, đơn a phải đang giao và đơn b phải đang chờ sự kiện nhận.
    if first_states != {a: "in_transit", b: "awaiting_acceptance"}:
        raise RuntimeError(f"Unexpected states before restart: {first_states}")
    if not (lane / "checkpoint/commits/0").is_file():
        raise RuntimeError("First micro-batch was not checkpointed")
    write_json(lane / "before_restart.json", {"pid": os.getpid(), "states": first_states, **first})


# Luồng lỗi, phần 2: tiến trình mới chạy tiếp từ checkpoint.
def resume_pilot(spark, run, meta):
    lane = run / "perturbed"
    first = load_json(lane / "before_restart.json")
    # Bắt buộc là tiến trình khác, nếu không thì chưa thử được việc khôi phục.
    if os.getpid() == first["pid"] or not (lane / "checkpoint/commits/0").is_file():
        raise RuntimeError("Recovery requires a new Python process and committed checkpoint")
    pending = all_files(lane)
    if len(pending) != 2:
        raise RuntimeError("Expected two unpublished replay files")
    publish(lane, pending)
    resumed = run_stream(spark, lane)
    # Phải tiếp tục từ batch 1, không chạy lại batch 0.
    if [p["batch_id"] for p in resumed["progress"] if p["input_rows"]] != [1, 2]:
        raise RuntimeError(f"Recovery did not continue from batch 1: {resumed}")
    write_json(lane / "after_restart.json", {"pid": os.getpid(), **resumed})
    reconcile(spark, run, lane, (meta["start_s"], meta["end_s"]), expected_duplicates=2, expected_buffered=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "resume", "full"))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    # Lần chạy mới cần thư mục mới. Riêng resume dùng lại thư mục của pilot.
    if args.action != "resume":
        run.mkdir(exist_ok=False, parents=True)
    spark = open_spark()
    try:
        if args.action == "resume":
            resume_pilot(spark, run, load_json(run / "scope.json"))
        else:
            meta = prepare(spark, run, args.action == "pilot")
            print(f"SCOPE {meta}", flush=True)
            normal = run / "normal"
            publish(normal, all_files(normal))
            write_json(normal / "progress.json", run_stream(spark, normal))
            reconcile(spark, run, normal, (meta["start_s"], meta["end_s"]))
            if args.action == "pilot":
                trial_pilot(spark, run, meta)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

