"""Replay one day of taxi pickups with simulated late arrivals and compare watermark settings."""

# BÀI THỰC HÀNH WATERMARK
# 1. Mỗi chuyến có giờ xảy ra thật (event time) và được gán thêm giờ đến giả lập (arrival time).
# 2. Chia sự kiện thành tệp theo giờ ĐẾN, mỗi tệp 30 phút là một micro-batch.
# 3. Đếm lượt đón theo cửa sổ 15 phút của giờ XẢY RA, với nhiều mức watermark.
# 4. So với batch: mất bao nhiêu lượt, giữ bao nhiêu trạng thái, kết quả chốt trễ bao lâu.
# 5. Tự tính trước số lượt sẽ bị loại theo quy tắc watermark, rồi đối chiếu với Spark.

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter

from pyspark.sql import Window, functions as F

from .pipeline import KEYS, LOCAL, count_windows, open_spark, prepare_pickups, read_zones

DAY = date(2025, 1, 15)
SLOT_S = 1800
# Phân bố độ trễ GIẢ LẬP: (tỷ lệ cộng dồn, trễ ít nhất, trễ nhiều nhất) tính bằng giây.
# 85% đến trong 2 phút, 10% trong 15 phút, 4% trong 1 giờ, 1% trễ 1-4 giờ.
DELAYS = [(0.85, 0, 120), (0.95, 120, 900), (0.99, 900, 3600), (1.0, 3600, 14400)]
# (tên, số phút watermark, output mode). None nghĩa là không đặt watermark.
VARIANTS = [
    ("none", None, "update"), ("10_minutes", 10, "update"), ("1_hour", 60, "update"),
    ("3_hours", 180, "update"), ("1_hour_append", 60, "append"),
]


# Gán giờ đến cho từng chuyến. Dùng hash thay cho số ngẫu nhiên để lần nào chạy cũng ra như nhau.
def add_arrivals(pickups):
    def uniform(seed):
        return F.pmod(F.xxhash64("trip_id", F.lit(seed)), F.lit(1_000_000)) / 1_000_000

    share, spread = uniform(1), uniform(2)
    delay = None
    for limit, low, high in DELAYS:
        value = low + spread * (high - low)
        delay = F.when(share < limit, value) if delay is None else delay.when(share < limit, value)
    return (
        pickups.withColumn("trip_id", F.monotonically_increasing_id())
        .withColumn("delay_s", delay.cast("long"))
        .withColumn("arrival_s", F.col("pickup_at").cast("long") + F.col("delay_s"))
        .withColumn("slot", F.floor(F.col("arrival_s") / SLOT_S))
    )


# Ghi mỗi khoảng 30 phút giờ đến thành một tệp. Chuyến đến trễ sẽ nằm ở tệp muộn hơn giờ xảy ra.
def publish_by_arrival(events, run_dir):
    staging, inbox = run_dir / "by_arrival", run_dir / "inbox"
    inbox.mkdir()
    events.repartition("slot").write.partitionBy("slot").parquet(staging.as_uri())
    slots = sorted(int(path.name.removeprefix("slot=")) for path in staging.glob("slot=*"))
    for index, slot in enumerate(slots):
        files = list((staging / f"slot={slot}").glob("*.parquet"))
        if len(files) != 1:
            raise ValueError(f"Expected one file for slot {slot}, got {len(files)}")
        target = inbox / f"{index:04}.parquet"
        files[0].replace(target)
        # Spark đọc theo thời gian sửa đổi của tệp.
        os.utime(target, (1_735_689_600 + index * 60,) * 2)
    return inbox, slots


# Chạy một mức watermark từ đầu với checkpoint riêng.
def run_variant(spark, schema, inbox, run_dir, name, minutes, mode):
    lane = run_dir / name
    updates = lane / "updates"
    updates.mkdir(parents=True)

    # Lưu kết quả của từng micro-batch. Ghi đè theo batch_id nên chạy lại không bị cộng hai lần.
    def save_batch(frame, batch_id):
        # Nối chuỗi thay vì dùng as_uri() cho cả đường dẫn, vì as_uri() đổi dấu "=" thành "%3D".
        frame.coalesce(1).write.mode("overwrite").parquet(f"{updates.as_uri()}/batch_id={batch_id}")

    source = spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(inbox.as_uri())
    # Watermark = giờ xảy ra lớn nhất đã thấy - số phút cho phép trễ.
    # Cửa sổ kết thúc trước mốc này được chốt, xóa khỏi trạng thái và không nhận thêm dòng nào.
    if minutes is not None:
        source = source.withWatermark("pickup_at", f"{minutes} minutes")
    started = perf_counter()
    query = (
        count_windows(source).writeStream
        # update: xuất mỗi khi số đếm đổi, kết quả có sớm nhưng còn thay đổi.
        # append: chỉ xuất một lần, sau khi cửa sổ đã chốt.
        .outputMode(mode).foreachBatch(save_batch)
        .option("checkpointLocation", (lane / "checkpoint").as_uri())
        .trigger(availableNow=True).start()
    )
    query.awaitTermination()
    progress = [
        {
            "batch_id": item["batchId"], "input_rows": item["numInputRows"],
            "watermark": item.get("eventTime", {}).get("watermark"),
            "state_rows": sum(op["numRowsTotal"] for op in item["stateOperators"]),
        }
        for item in query.recentProgress
    ]
    return round(perf_counter() - started, 1), progress


# Bảng cuối cùng: mỗi khóa lấy bản cập nhật mới nhất, vì mỗi bản đã là tổng tích lũy.
def final_counts(spark, lane):
    updates = spark.read.parquet((lane / "updates").as_uri())
    newest = Window.partitionBy(*KEYS).orderBy(F.desc("batch_id"))
    return (
        updates.withColumn("version", F.row_number().over(newest))
        .withColumn("versions", F.count("*").over(Window.partitionBy(*KEYS)))
        .where("version = 1").drop("version")
    )


# Tự tính số lượt bị loại, độc lập với phần streaming.
# Spark dùng watermark của micro-batch liền trước để loại dòng trễ. Watermark đó lại tính từ các tệp
# trước nữa. Vì vậy dòng trong tệp b chỉ bị so với giờ lớn nhất của các tệp 0..b-2.
def expected_loss(spark, events, slots, minutes):
    if minutes is None:
        return 0
    newest = {row.slot: row.newest for row in events.groupBy("slot").agg(
        F.max(F.col("pickup_at").cast("long")).alias("newest")).collect()}
    rows = [
        (slot, max(newest[earlier] for earlier in slots[:index - 1]) - minutes * 60 if index >= 2 else 0)
        for index, slot in enumerate(slots)
    ]
    # Dựng bảng nhỏ bằng SQL để không phải mở tiến trình Python trên Windows.
    marks = spark.sql("SELECT * FROM VALUES " + ", ".join(f"({slot}L, {mark}L)" for slot, mark in rows) + " AS t(slot, mark)")
    window_end = (F.floor(F.col("pickup_at").cast("long") / 900) + 1) * 900
    return events.join(F.broadcast(marks), "slot").where(window_end <= F.col("mark")).count()


# So một mức watermark với batch và tính các chỉ số đánh đổi.
def evaluate(spark, batch, events, slots, run_dir, name, minutes, mode, progress):
    final = final_counts(spark, run_dir / name).persist()
    try:
        # Left join từ batch để thấy cả cửa sổ bị mất hoàn toàn.
        joined = batch.withColumnRenamed("pickup_count", "truth").join(final, KEYS, "left")
        result = joined.agg(
            F.sum("truth").alias("batch_pickups"), F.coalesce(F.sum("pickup_count"), F.lit(0)).alias("stream_pickups"),
            F.count("*").alias("batch_cells"),
            F.count(F.when(~F.col("truth").eqNullSafe(F.col("pickup_count")), 1)).alias("cells_wrong"),
            F.count(F.when(F.col("pickup_count").isNull(), 1)).alias("cells_missing"),
            F.count(F.when(F.col("pickup_count") > F.col("truth"), 1)).alias("cells_too_high"),
            F.max("versions").alias("most_versions"),
        ).first().asDict()
        result["extra_cells"] = final.join(batch, KEYS, "left_anti").count()
        result["lost"] = result["batch_pickups"] - result["stream_pickups"]
        result["max_state_rows"] = max(item["state_rows"] for item in progress)
        result["last_state_rows"] = progress[-1]["state_rows"]
        result["expected_late_loss"] = expected_loss(spark, events, slots, minutes)
        if mode == "append":
            # Độ trễ chốt = lúc tệp của batch kết thúc - lúc cửa sổ kết thúc. Batch không có dữ liệu mới
            # ở cuối luồng không ứng với tệp nào nên không tính.
            origin = slots[0]
            if slots != list(range(origin, origin + len(slots))):
                raise RuntimeError("Arrival slots have a gap, so batch ids do not map to clock time")
            wait = (F.lit(origin + 1) + F.col("batch_id")) * SLOT_S - F.col("window_end").cast("long")
            result["p50_final_delay_min"] = final.where(F.col("batch_id") < len(slots)).agg(
                F.percentile(wait / 60, F.lit(.5))).first()[0]
            # Cửa sổ cuối ngày chưa được watermark vượt qua nên append chưa xuất ra.
            emitted_to = final.agg(F.max("window_end")).first()[0]
            result["not_emitted_yet"] = batch.where(F.col("window_end") > F.lit(emitted_to)).agg(
                F.sum("pickup_count")).first()[0] or 0
        return result
    finally:
        final.unpersist()


def check(report, files_rows):
    results = {item["name"]: item for item in report["variants"]}
    update = [item for item in report["variants"] if item["mode"] == "update"]
    append = results["1_hour_append"]
    return {
        # Mỗi micro-batch đọc đúng một tệp, theo đúng thứ tự.
        "one_file_per_batch": all(
            [p["input_rows"] for p in item["progress"] if p["input_rows"]] == files_rows for item in report["variants"]),
        "no_watermark_matches_batch": results["none"]["lost"] == results["none"]["cells_wrong"] == 0,
        "loss_matches_rule": all(item["lost"] == item["expected_late_loss"] for item in update),
        "never_overcounts": all(item["cells_too_high"] == item["extra_cells"] == 0 for item in report["variants"]),
        "longer_watermark_loses_less": results["10_minutes"]["lost"] >= results["1_hour"]["lost"] >= results["3_hours"]["lost"],
        "append_emits_once": append["most_versions"] == 1,
        "append_gap_explained": append["lost"] == append["expected_late_loss"] + append["not_emitted_yet"],
    }


LABELS = {"none": "No watermark", "10_minutes": "10 minutes", "1_hour": "1 hour", "3_hours": "3 hours"}


# Vẽ hai mặt của đánh đổi: số lượt bị mất và lượng trạng thái phải giữ.
def figures(report):
    import matplotlib.pyplot as plt

    rows = [item for item in report["variants"] if item["mode"] == "update"]
    colors = {"none": "#8a8f91", "10_minutes": "#c96a2b", "1_hour": "#0081a0", "3_hours": "#5b4b9a"}
    figure, (loss, state) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained", width_ratios=[1, 1.35])
    values = [100 * item["lost"] / item["batch_pickups"] for item in rows]
    loss.barh([LABELS[item["name"]] for item in rows], values, color=[colors[item["name"]] for item in rows], height=.6)
    for y, (value, item) in enumerate(zip(values, rows, strict=True)):
        loss.text(value + max(values) * .02, y, f"{value:.2f}% ({item['lost']:,})", va="center", fontsize=9)
    loss.invert_yaxis()
    loss.set_xlim(0, max(values) * 1.5)
    loss.set_xticks([])
    loss.tick_params(length=0)
    loss.spines[["top", "right", "bottom"]].set_visible(False)
    loss.set_title("Pickups dropped as too late", loc="left", fontsize=10)
    for item in rows:
        points = [p["state_rows"] for p in item["progress"] if p["input_rows"]]
        hours = [(index + 1) * SLOT_S / 3600 for index in range(len(points))]
        state.plot(hours, points, color=colors[item["name"]], linewidth=2)
        state.annotate(LABELS[item["name"]], (hours[-1], points[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    state.set_xlim(0, hours[-1] * 1.25)
    state.set_ylim(0)
    # Trục chỉ vẽ đến hết dữ liệu để không cắt qua nhãn bên phải.
    state.spines["bottom"].set_bounds(0, hours[-1])
    state.set_xticks(range(0, 29, 4))
    state.set_xlabel("Hours since the first arrival")
    state.grid(axis="y", alpha=.2)
    state.spines[["top", "right"]].set_visible(False)
    state.set_title("Window counts kept in state", loc="left", fontsize=10)
    return {"watermark_tradeoff": figure}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    # Dữ liệu một ngày rất nhỏ, 2 partition là đủ và giảm số tệp trạng thái phải ghi.
    spark.conf.set("spark.sql.shuffle.partitions", 2)
    spark.conf.set("spark.sql.streaming.numRecentProgressUpdates", 1000)
    try:
        zones = read_zones(spark, LOCAL / "raw")
        _, classified = prepare_pickups(spark, LOCAL / "raw", zones, DAY, DAY + timedelta(days=1))
        clean = classified.where("status = 'accepted'").select("pickup_at", "pickup_location_id")
        # Ghi ra tệp rồi đọc lại, để mọi bước sau dùng chung một bộ giờ đến.
        add_arrivals(clean).write.parquet((run / "events").as_uri())
        classified.unpersist()
        events = spark.read.parquet((run / "events").as_uri())
        inbox, slots = publish_by_arrival(events, run)
        schema = events.drop("slot").schema
        # Kết quả batch là đáp án chuẩn: có đủ mọi chuyến, không quan tâm giờ đến.
        count_windows(events).write.parquet((run / "batch_15m").as_uri())
        batch = spark.read.parquet((run / "batch_15m").as_uri()).persist()
        by_slot = {row.slot: row["count"] for row in events.groupBy("slot").count().collect()}

        report = {
            "day": str(DAY), "slot_minutes": SLOT_S // 60, "files": len(slots), "simulated_delays": DELAYS,
            "delay_over_minutes": events.agg(*[
                F.count(F.when(F.col("delay_s") > m * 60, 1)).alias(str(m)) for m in (10, 60, 180)]).first().asDict(),
            "variants": [],
        }
        for name, minutes, mode in VARIANTS:
            seconds, progress = run_variant(spark, schema, inbox, run, name, minutes, mode)
            result = evaluate(spark, batch, events, slots, run, name, minutes, mode, progress)
            report["variants"].append({
                "name": name, "watermark_minutes": minutes, "mode": mode, "seconds": seconds, **result, "progress": progress,
            })
            print(name, {"seconds": seconds, **result}, flush=True)
        report["checks"] = check(report, [by_slot[slot] for slot in slots])
        (run / "late_data.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("CHECKS", report["checks"], flush=True)
        if not all(report["checks"].values()):
            raise RuntimeError("Watermark results do not follow the expected rule, see late_data.json")
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in figures(report).items():
            figure.savefig(args.figures_dir / f"{name}.png", dpi=150)
            plt.close(figure)
        print("LATE_DATA_OK", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
