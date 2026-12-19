"""Canonical orders and 15-minute business metrics for LaDe-D."""

# Chuẩn hóa đơn hàng và tính số đơn đang giao theo khu vực × 15 phút.

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pyspark.sql import Window, functions as F

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "data/day2_lade"
RAW = LOCAL / "raw/delivery_jl.parquet"
CLOCK = "Asia/Shanghai"
# Dữ liệu gốc chỉ có tháng-ngày. Gắn năm quy ước 2000 để sắp được thứ tự thời gian.
REFERENCE_YEAR = 2000
# Một ô thời gian = 900 giây = 15 phút.
STEP = 900
# Khóa duy nhất của một đơn.
KEY = ["city", "order_id"]
ORDER_COLUMNS = ["city", "order_id", "region_id", "accepted_s", "delivered_s", "status", "duration_s"]


# Đổi chuỗi "MM-dd HH:mm:ss" thành số giây. Chuỗi sai định dạng thành NULL thay vì gây lỗi.
def timestamp(name):
    return F.try_to_timestamp(
        F.concat(F.lit(f"{REFERENCE_YEAR}-"), F.trim(F.col(name))),
        F.lit("yyyy-MM-dd HH:mm:ss"),
    ).cast("long")


# Đọc dữ liệu gốc và gắn nhãn từng đơn: giữ lại, hoặc lý do bị loại.
def clean_source(spark, raw_path=RAW):
    raw = spark.read.parquet(raw_path.as_uri())
    base = raw.select(
        F.trim("city").alias("city"), F.col("order_id").cast("long").alias("order_id"),
        F.col("region_id").cast("long").alias("region_id"),
        F.col("courier_id").cast("long").alias("courier_id"),
        "aoi_type", "ds", F.trim("accept_time").alias("accept_time"),
        F.trim("delivery_time").alias("delivery_time"),
    )
    # Bỏ các dòng giống hệt nhau.
    unique = base.dropDuplicates()
    # Sau khi bỏ bản sao, đơn nào vẫn có hơn một dòng nghĩa là thông tin mâu thuẫn.
    multiplicity = Window.partitionBy(*KEY)
    classified = (
        unique.withColumn("versions", F.count("*").over(multiplicity))
        .withColumn("accepted_s", timestamp("accept_time"))
        .withColumn("delivered_s", timestamp("delivery_time"))
        .withColumn(
            "decision",
            F.when(
                # Kiểm tra lần lượt: thiếu khóa, mâu thuẫn, sai giờ nhận, sai giờ giao, giao trước khi nhận.
                F.col("city").isNull() | (F.col("city") == "")
                | F.col("order_id").isNull() | F.col("region_id").isNull(), "missing_key"
            )
            .when(F.col("versions") > 1, "conflicting_order")
            .when(F.col("accepted_s").isNull(), "invalid_accept_time")
            .when(F.col("delivered_s").isNull() & F.col("delivery_time").isNotNull()
                  & (F.col("delivery_time") != ""), "invalid_delivery_time")
            .when(F.col("delivered_s") < F.col("accepted_s"), "delivery_before_acceptance")
            .otherwise("retained"),
        )
    )
    return raw, classified


# Thêm trạng thái và thời lượng giao. Chưa có giờ giao nghĩa là đang giao.
def complete_orders(frame):
    return (
        frame.withColumn("status", F.when(F.col("delivered_s").isNull(), "in_transit").otherwise("delivered"))
        .withColumn("duration_s", F.col("delivered_s") - F.col("accepted_s"))
    )


# Đổi số giây thành nhãn tháng-ngày để hiển thị.
def date_label(seconds):
    return datetime.fromtimestamp(seconds, ZoneInfo(CLOCK)).strftime("%m-%d")


# Chọn khoảng thời gian chạy: một ngày (pilot) hoặc toàn bộ dữ liệu.
def choose_scope(orders, pilot):
    if pilot:
        # Ưu tiên ngày đông đơn và có đơn chuyển tiếp qua nửa đêm, để thử được trường hợp khó.
        day_key = F.to_date(F.timestamp_seconds("accepted_s"))
        candidates = orders.groupBy(day_key.alias("day")).count()
        crossed = (
            orders.where(F.col("delivered_s").isNotNull())
            .withColumn("next_day", F.date_add(day_key, 1))
            .where(F.col("delivered_s") >= F.col("next_day").cast("timestamp").cast("long"))
            .select(F.col("next_day").alias("day")).distinct().withColumn("has_carry", F.lit(True))
        )
        day = candidates.join(crossed, "day", "left").orderBy(
            F.desc_nulls_last("has_carry"), F.desc("count"), "day"
        ).first().day
        start = int(datetime.combine(day, datetime.min.time(), ZoneInfo(CLOCK)).timestamp())
        return start, start + 86400
    # Chạy toàn bộ: làm tròn hai đầu theo mốc 15 phút.
    limits = orders.agg(
        F.min("accepted_s").alias("first"),
        F.max(F.greatest("accepted_s", "delivered_s")).alias("last"),
    ).first()
    return (limits.first // STEP) * STEP, (limits.last // STEP + 1) * STEP


# Lấy các đơn có hoạt động trong khoảng [start, end).
# Đơn giao sau thời điểm end được coi là vẫn đang giao.
def scope_orders(orders, start, end):
    return complete_orders(
        orders.where(
            (F.col("accepted_s") < end) & (F.col("delivered_s").isNull() | (F.col("delivered_s") >= start))
        ).withColumn(
            "delivered_s", F.when(F.col("delivered_s") < end, F.col("delivered_s"))
        )
    )


def daily_panel(spark, orders, start, end, count_intervals=False):
    """Bảng khu vực × 15 phút: số đơn nhận, giao và đang giao. count_intervals=True là cách tính của batch."""
    # Lưới đầy đủ khu vực × mốc 15 phút, để ô không có đơn vẫn hiện số 0.
    zones = orders.select("city", "region_id").distinct()
    slots = spark.range(start + STEP, end + 1, STEP).select(F.col("id").alias("end_s"))
    grid = zones.crossJoin(slots)
    # Đếm đơn nhận và đơn giao trong từng ô. Ô được đặt tên theo mốc kết thúc.
    accepts = (
        orders.where(F.col("accepted_s") >= start)
        .groupBy("city", "region_id", ((F.col("accepted_s") / STEP).cast("long") * STEP + STEP).alias("end_s"))
        .count().withColumnRenamed("count", "accepted")
    )
    deliveries = (
        orders.where(F.col("delivered_s") >= start)
        .groupBy("city", "region_id", ((F.col("delivered_s") / STEP).cast("long") * STEP + STEP).alias("end_s"))
        .count().withColumnRenamed("count", "delivered")
    )
    keys = ["city", "region_id", "end_s"]
    counts = grid.join(accepts, keys, "left").join(deliveries, keys, "left").fillna(0, ["accepted", "delivered"])
    # Hai cách tính độc lập cho cùng một chỉ số. Nếu khớp nhau thì kết quả đáng tin hơn.
    if count_intervals:
        # Cách batch: trải mỗi đơn ra các mốc 15 phút mà đơn còn đang giao, rồi đếm.
        first = F.greatest(F.lit(start + STEP), (F.col("accepted_s") / STEP).cast("long") * STEP + STEP)
        last = F.least(F.lit(end), (F.coalesce("delivered_s", F.lit(end)) / STEP).cast("long") * STEP)
        active = (
            orders.select("city", "region_id", first.alias("first"), last.alias("last"))
            .where("first <= last")
            .select("city", "region_id", F.explode(F.sequence("first", "last", F.lit(STEP))).alias("end_s"))
            .groupBy(*keys).count().withColumnRenamed("count", "in_transit")
        )
        counts = counts.join(active, keys, "left").fillna(0, ["in_transit"])
    else:
        # Cách streaming: tồn đầu kỳ + lượt nhận lũy kế - lượt giao lũy kế.
        opening = (
            orders.where(F.col("accepted_s") < start).groupBy("city", "region_id")
            .count().withColumnRenamed("count", "opening")
        )
        # Cửa sổ chạy từ đầu đến dòng hiện tại, dùng để cộng lũy kế.
        chronology = Window.partitionBy("city", "region_id").orderBy("end_s").rowsBetween(Window.unboundedPreceding, 0)
        counts = counts.join(opening, ["city", "region_id"], "left").fillna(0, ["opening"]).withColumn(
            "in_transit", F.col("opening") + F.sum(F.col("accepted") - F.col("delivered")).over(chronology)
        )
    return counts.select("city", "region_id", F.timestamp_seconds("end_s").alias("window_end"),
                         "accepted", "delivered", "in_transit")

