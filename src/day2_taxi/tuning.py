"""Measure Spark tuning choices on January TLC trips, one before/after pair at a time.

Every variant of an experiment must return the same answer. Timings are medians of
repeated runs after one warm-up run, so they describe this machine only.
"""

# ĐO TÁC DỤNG CỦA TỪNG CÁCH TỐI ƯU
# - Mỗi thí nghiệm so vài cách viết cho cùng một kết quả.
# - Mỗi cách chạy 1 lần khởi động, đo nhiều lần rồi lấy trung vị.
# - Nếu các cách cho đáp án khác nhau, chương trình dừng và báo lỗi.

import argparse
import json
import os
import platform
import re
import shutil
from pathlib import Path
from statistics import median
from time import perf_counter

from pyspark.sql import functions as F

from .pipeline import LOCAL, open_spark, read_zones

SOURCE = LOCAL / "raw" / "yellow_tripdata_2025-01.parquet"
# Số khóa phụ dùng để chia nhỏ khu vực đông chuyến trong thử nghiệm skew.
SALTS = 32
SKEW_PARTITIONS = 16
BUCKETS = ["short", "medium", "long"]
# Cấu hình nền: tắt AQE và tắt tự động broadcast (-1) để thấy riêng tác dụng của từng thứ.
# Mặc định Spark 3.5 bật cả hai.
BASE_CONF = {
    "spark.sql.adaptive.enabled": "false",
    "spark.sql.shuffle.partitions": "8",
    "spark.sql.autoBroadcastJoinThreshold": "-1",
}


# Cùng một quy tắc phân loại quãng đường, viết theo 3 cách.
# Cách 1: hàm Python thường. Dữ liệu phải chuyển sang tiến trình Python, hàm được gọi cho từng dòng.
def bucket_python(miles):
    if miles is None:
        return None
    return "short" if miles < 2 else "medium" if miles < 10 else "long"


# Cách 2: hàm có sẵn của Spark. Chạy trong JVM và được Catalyst tối ưu.
def bucket_native(column):
    return F.when(column < 2, "short").when(column < 10, "medium").when(column.isNotNull(), "long")


# Cách 3: pandas UDF, chuyển và xử lý dữ liệu theo khối qua Arrow.
def bucket_udfs():
    import pandas as pd

    @F.pandas_udf("string")
    def vectorized(miles: pd.Series) -> pd.Series:
        return pd.cut(miles, [-float("inf"), 2, 10, float("inf")], right=False, labels=BUCKETS).astype(object)

    return F.udf(bucket_python, "string"), vectorized


def executed_plan(frame):
    """Lấy execution plan dạng chữ. Khi bật AQE, gọi sau khi đã chạy để có bản cuối."""
    return frame._jdf.queryExecution().executedPlan().toString()


# Đếm các phép toán quan trọng trong plan. Exchange là shuffle, thường là bước tốn kém nhất.
def plan_operators(plan):
    # Khi bật AQE, plan chứa cả bản đầu và bản cuối. Chỉ lấy bản cuối.
    final = plan.split("== Initial Plan ==")[0]
    names = ["BroadcastHashJoin", "SortMergeJoin", "Exchange", "BroadcastExchange", "Sort",
             "AQEShuffleRead", "BatchEvalPython", "ArrowEvalPython", "InMemoryTableScan"]
    return {name: count for name in names if (count := len(re.findall(rf"(?<![A-Za-z]){name}\b", final)))}


def stage_totals(spark, group):
    """Lấy lượng shuffle và số task từ kho trạng thái của Spark, dùng được cả khi tắt Spark UI."""
    context = spark.sparkContext
    # Chờ Spark ghi xong số liệu của các task, tránh đọc thiếu.
    context._jsc.sc().listenerBus().waitUntilEmpty()
    store, tracker = context._jsc.sc().statusStore(), context.statusTracker()
    stages = {sid for job in tracker.getJobIdsForGroup(group) for sid in tracker.getJobInfo(job).stageIds}
    written = tasks = 0
    for stage_id in stages:
        stage = store.lastStageAttempt(stage_id)
        written += stage.shuffleWriteBytes()
        tasks += stage.numCompleteTasks()
    return {"shuffle_write_mb": round(written / 1e6, 2), "tasks": tasks}


# Khung đo: chạy từng cách, ghi thời gian, shuffle, số task và execution plan.
class Bench:
    def __init__(self, spark, run_dir, repeats):
        self.spark, self.repeats, self.results = spark, repeats, []
        self.plans = run_dir / "plans"
        self.plans.mkdir()

    def compare(self, experiment, variants):
        """variants: danh sách (tên, cấu hình riêng, hàm trả về các DataFrame cần tính)."""
        answers = []
        for name, conf, build in variants:
            # Đặt lại cấu hình nền trước, rồi mới áp phần riêng của từng cách.
            for key, value in {**BASE_CONF, **conf}.items():
                self.spark.conf.set(key, value)
            seconds = []
            for attempt in range(self.repeats + 1):
                # Spark nhận ra dữ liệu đã cache qua plan. Không xóa thì lần đo sau sẽ nhanh giả tạo.
                self.spark.catalog.clearCache()
                group = f"{experiment}/{name}/{attempt}"
                # Gắn tên nhóm để sau đó lấy đúng số liệu của lần chạy này.
                self.spark.sparkContext.setJobGroup(group, group)
                started = perf_counter()
                frames = build()
                # collect() buộc Spark tính thật. Trước đó các phép biến đổi mới chỉ được khai báo (lazy).
                rows = [sorted(map(str, frame.collect())) for frame in frames]
                seconds.append(perf_counter() - started)
            plan = "\n\n".join(executed_plan(frame) for frame in frames)
            (self.plans / f"{experiment}__{name}.txt").write_text(plan, encoding="utf-8")
            answers.append(rows)
            result = {
                # seconds[1:] bỏ lần chạy khởi động.
                "experiment": experiment, "variant": name, "median_s": round(median(seconds[1:]), 3),
                "min_s": round(min(seconds[1:]), 3), "max_s": round(max(seconds[1:]), 3),
                **stage_totals(self.spark, group), "operators": plan_operators(plan),
            }
            self.results.append(result)
            print(result, flush=True)
        self.spark.catalog.clearCache()
        # Tối ưu chỉ có ý nghĩa khi kết quả không đổi.
        if any(answer != answers[0] for answer in answers):
            raise RuntimeError(f"Variants of {experiment} disagree")


# Năm thí nghiệm về tốc độ.
def speed_experiments(bench, trips, trips_csv, zones):
    plain_udf, vector_udf = bucket_udfs()
    zone = F.col("PULocationID")

    # Thí nghiệm 1: CSV phải đọc cả dòng, Parquet chỉ đọc đúng cột cần.
    def by_zone(frame):
        return lambda: [frame.groupBy("PULocationID").count()]

    bench.compare("scan", [("csv", {}, by_zone(trips_csv)), ("parquet", {}, by_zone(trips))])

    # Thí nghiệm 2: các kiểu join giữa bảng chuyến lớn và bảng khu vực nhỏ.
    def joined(dimension):
        return lambda: [
            trips.join(dimension, zone == F.col("pickup_location_id")).groupBy("Borough")
            .agg(F.count("*").alias("trips"), F.max("trip_distance").alias("longest"))
        ]

    wide = {"spark.sql.shuffle.partitions": "200"}
    bench.compare("join", [
        ("sort_merge", wide, joined(zones)),
        ("sort_merge_aqe", {**wide, "spark.sql.adaptive.enabled": "true"}, joined(zones)),
        ("broadcast", wide, joined(F.broadcast(zones))),
        ("broadcast_aqe", {**wide, "spark.sql.adaptive.enabled": "true"}, joined(F.broadcast(zones))),
    ])

    # Thí nghiệm 3: số partition sau shuffle. Quá nhiều partition nhỏ sẽ tốn công quản lý task.
    def by_hour():
        return [trips.groupBy("PULocationID", F.hour("tpep_pickup_datetime").alias("hour")).count()]

    bench.compare("shuffle_partitions", [("200_default", wide, by_hour), ("8", {}, by_hour)])

    # Thí nghiệm 4: Python UDF, pandas UDF và hàm có sẵn.
    def bucketed(function):
        return lambda: [trips.groupBy(function(F.col("trip_distance")).alias("bucket")).count()]

    bench.compare("udf", [
        ("python_udf", {}, bucketed(plain_udf)),
        ("pandas_udf", {}, bucketed(vector_udf)),
        ("native", {}, bucketed(bucket_native)),
    ])

    # Thí nghiệm 5: ba báo cáo dùng chung một bước tốn kém, có và không có persist().
    def three_reports(cache):
        def build():
            # Dùng Python UDF để bước chung đủ tốn kém, khi đó cache mới có ý nghĩa.
            shared = trips.select("PULocationID", "payment_type", "tpep_pickup_datetime",
                                  plain_udf("trip_distance").alias("bucket"))
            if cache:
                shared = shared.persist()
            return [shared.groupBy("bucket", column).count() for column in
                    ("PULocationID", "payment_type", F.hour("tpep_pickup_datetime").alias("hour"))]
        return build

    bench.compare("cache", [("recompute", {}, three_reports(False)), ("persist", {}, three_reports(True))])


def skew_experiment(spark, trips, zones):
    """Đếm số dòng mỗi partition phải xử lý khi join theo khu vực, trước và sau khi thêm salt."""
    rows = trips.select("PULocationID", "trip_distance")
    # Salt: thêm số phụ 0..31 vào mỗi chuyến, khu vực đông được chia thành 32 phần nhỏ.
    salted_rows = rows.withColumn("salt", F.pmod(F.xxhash64("trip_distance", F.monotonically_increasing_id()), F.lit(SALTS)))
    # Bảng khu vực phải nhân lên 32 bản để mọi phần đều tìm được dòng tương ứng.
    salted_zones = zones.crossJoin(spark.range(SALTS).select(F.col("id").alias("salt")))
    on_zone = F.col("PULocationID") == F.col("pickup_location_id")
    # AQE tự phát hiện và tách partition lớn.
    aqe = {
        "spark.sql.adaptive.enabled": "true",
        # Ngưỡng mặc định là 256 MB và 64 MB, lớn hơn dữ liệu này nhiều. Hạ xuống chỉ để thấy cơ chế.
        "spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes": "512KB",
        "spark.sql.adaptive.skewJoin.skewedPartitionFactor": "1.5",
        "spark.sql.adaptive.advisoryPartitionSizeInBytes": "1MB",
        "spark.sql.adaptive.coalescePartitions.enabled": "false",
    }
    # Ba cách chia: theo khu vực, thêm salt, và để AQE tự tách.
    variants = [
        ("plain", {}, lambda: rows.join(zones, on_zone)),
        ("salted", {}, lambda: salted_rows.join(salted_zones, on_zone & (salted_rows.salt == salted_zones.salt))),
        ("aqe_skew_join", aqe, lambda: rows.join(zones, on_zone)),
    ]
    output = {}
    try:
        for name, conf, build in variants:
            for key, value in {**BASE_CONF, "spark.sql.shuffle.partitions": str(SKEW_PARTITIONS), **conf}.items():
                spark.conf.set(key, value)
            # Đếm bằng hàm có sẵn để không phải mở tiến trình Python.
            # Phải dùng đến trip_distance. Nếu không, Catalyst bỏ cột này và shuffle quá nhỏ để AQE tách.
            per_partition = build().groupBy(F.spark_partition_id().alias("part")).agg(
                F.count("*").alias("rows"), F.sum("trip_distance").alias("miles")
            )
            sizes = [row["rows"] for row in per_partition.collect()]
            # Mỗi phần tử là số dòng của một partition.
            sizes.sort(reverse=True)
            output[name] = {
                "partitions": len(sizes), "rows": sum(sizes), "largest": sizes[0], "smallest": sizes[-1],
                "largest_over_mean": round(sizes[0] / (sum(sizes) / len(sizes)), 2), "sizes": sizes,
            }
            print("SKEW", name, {k: v for k, v in output[name].items() if k != "sizes"}, flush=True)
    finally:
        for key in aqe:
            spark.conf.unset(key)
    # Chia kiểu nào thì tổng số dòng cũng phải như nhau.
    if len({item["rows"] for item in output.values()}) != 1:
        raise RuntimeError("Skew variants returned different row counts")
    return output


# Tên hiển thị trên biểu đồ.
LABELS = {
    "scan": ("File format: count by zone", {"csv": "CSV", "parquet": "Parquet"}),
    "join": ("Join with 262 zones", {"sort_merge": "Sort-merge", "sort_merge_aqe": "Sort-merge + AQE", "broadcast": "Broadcast", "broadcast_aqe": "Broadcast + AQE"}),
    "shuffle_partitions": ("Shuffle partitions", {"200_default": "200 (default)", "8": "8"}),
    "udf": ("Distance bucket function", {"python_udf": "Python UDF", "pandas_udf": "pandas UDF", "native": "Built-in"}),
    "cache": ("Three reports from one input", {"recompute": "Recompute", "persist": "persist()"}),
}


# Vẽ hai biểu đồ: thời gian từng cách và phân bố dòng giữa các partition.
def figures(report):
    import matplotlib.pyplot as plt

    groups = {key: [r for r in report["timings"] if r["experiment"] == key] for key in LABELS}
    speed, axes = plt.subplots(len(groups), 1, figsize=(8.5, 8), layout="constrained",
                               gridspec_kw={"height_ratios": [len(rows) + .6 for rows in groups.values()]})
    for ax, (key, rows) in zip(axes, groups.items(), strict=True):
        title, names = LABELS[key]
        best = min(row["median_s"] for row in rows)
        colors = ["#096a75" if row["median_s"] == best else "#b9c4c6" for row in rows]
        values = [row["median_s"] for row in rows]
        ax.barh([names[row["variant"]] for row in rows], values, color=colors, height=.62)
        for y, value in enumerate(values):
            ax.text(value + max(values) * .012, y, f"{value:.2f} s", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.14)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    speed.suptitle("Same answer, different run time (median seconds, each panel has its own scale)", fontsize=11)

    names = {"plain": "Join on zone", "salted": f"Zone + {SALTS} salts", "aqe_skew_join": "AQE skew join"}
    skew, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes, names.items(), strict=True):
        item = report["skew"][key]
        ax.bar(range(len(item["sizes"])), [size / 1000 for size in item["sizes"]], color="#096a75", width=.8)
        mean = item["rows"] / item["partitions"] / 1000
        ax.axhline(mean, color="#a04a21", linewidth=1.2)
        ax.set_title(f"{title}\nlargest = {item['largest_over_mean']:.2f} × mean", loc="left", fontsize=10)
        ax.set_xticks([])
        ax.set_xlabel(f"{item['partitions']} partitions, largest first")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Rows (thousands), line = mean")
    return {"tuning_speed": speed, "tuning_skew": skew}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--figures-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    # local[2, 4]: 2 luồng, mỗi task được thử tối đa 4 lần. Trên Windows, mỗi task dùng Python phải mở
    # một tiến trình mới và Spark chỉ chờ 10 giây, nên máy đang bận có thể làm task lỗi nhất thời.
    spark = open_spark("local[2, 4]")
    spark.sparkContext.setLogLevel("ERROR")
    csv_dir = run / "trips_csv"
    try:
        trips = spark.read.parquet(SOURCE.as_uri())
        zones = read_zones(spark, LOCAL / "raw")
        # Tạo bản CSV tạm từ cùng dữ liệu để so định dạng công bằng. Bản này được xóa ở cuối.
        trips.write.option("header", True).csv(csv_dir.as_uri())
        csv_mb = sum(path.stat().st_size for path in csv_dir.glob("*.csv")) / 1e6
        trips_csv = spark.read.schema(trips.schema).option("header", True).csv(csv_dir.as_uri())
        bench = Bench(spark, run, args.repeats)
        speed_experiments(bench, trips, trips_csv, zones)
        report = {
            "environment": {
                "spark": spark.version, "python": platform.python_version(), "system": platform.system(),
                "master": spark.sparkContext.master, "cpus": os.cpu_count(), "repeats": args.repeats,
            },
            "rows": trips.count(), "parquet_mb": round(SOURCE.stat().st_size / 1e6, 1), "csv_mb": round(csv_mb, 1),
            "timings": bench.results, "skew": skew_experiment(spark, trips, zones),
        }
        (run / "tuning.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in figures(report).items():
            figure.savefig(args.figures_dir / f"{name}.png", dpi=150)
            plt.close(figure)
        print("TUNING_OK", flush=True)
    finally:
        spark.stop()
        shutil.rmtree(csv_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
