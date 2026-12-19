"""Reconstruct courier routes from LaDe-D orders with window functions.

Duration of each order is split at the moment its courier becomes free:
    wait   = time from acceptance until the courier finishes the previous delivery
    active = time from that moment (or acceptance, if later) until this delivery
The two parts always add up to the recorded duration.
"""

# DỰNG LẠI HÀNH TRÌNH TÀI XẾ
# Mỗi đơn là một dòng rời. Dùng window function để nối chúng thành chuỗi điểm giao.
# Thời lượng mỗi đơn được tách làm hai phần, luôn cộng lại đúng bằng thời lượng gốc:
#   chờ (wait)     = từ lúc nhận đơn đến lúc tài xế giao xong đơn liền trước
#   xử lý (active) = từ lúc đó (hoặc lúc nhận đơn, nếu muộn hơn) đến lúc giao xong

import argparse
import json
from pathlib import Path

from pyspark.sql import Window, functions as F

from .data import KEY, RAW, clean_source
from .pipeline import open_spark

# Nghỉ quá 60 phút giữa hai lần giao thì coi là bắt đầu phiên mới.
SESSION_GAP_S = 3600
# Bán kính trung bình của Trái Đất (km), dùng cho công thức haversine.
EARTH_KM = 6371.0088
# Khung tọa độ rộng quanh thành phố Jilin. Chỉ cần loại được (0, 0) và các giá trị lỗi tương tự.
LAT_RANGE, LNG_RANGE = (43.0, 45.0), (125.5, 128.0)


def distance_km(lat1, lng1, lat2, lng2):
    """Khoảng cách đường chim bay (haversine), viết bằng hàm có sẵn để Spark tối ưu được."""
    lat1, lng1, lat2, lng2 = (F.radians(value) for value in (lat1, lng1, lat2, lng2))
    half = F.pow(F.sin((lat2 - lat1) / 2), 2) + F.cos(lat1) * F.cos(lat2) * F.pow(F.sin((lng2 - lng1) / 2), 2)
    return 2 * EARTH_KM * F.asin(F.sqrt(F.least(half, F.lit(1.0))))


# Tọa độ dùng được khi nằm trong vùng Jilin. Giá trị trống được coi là không dùng được.
def usable(lat, lng):
    return F.coalesce(F.col(lat).between(*LAT_RANGE) & F.col(lng).between(*LNG_RANGE), F.lit(False))


# Đọc các đơn hợp lệ kèm tọa độ. Mỗi đơn là một điểm giao.
def load_stops(spark, raw_path=RAW):
    raw, classified = clean_source(spark, raw_path)
    orders = classified.where("decision = 'retained' AND delivered_s IS NOT NULL AND courier_id IS NOT NULL").select(
        *KEY, "region_id", "courier_id", "accepted_s", "delivered_s"
    )
    places = raw.select(
        F.trim("city").alias("city"), "order_id", "lat", "lng", "accept_gps_lat", "accept_gps_lng",
        "delivery_gps_lat", "delivery_gps_lng",
    ).dropDuplicates(KEY)
    return (
        orders.join(places, KEY)
        .withColumn("address_ok", usable("lat", "lng"))
        .withColumn("accept_gps_ok", usable("accept_gps_lat", "accept_gps_lng"))
        .withColumn("delivery_gps_ok", usable("delivery_gps_lat", "delivery_gps_lng"))
        .withColumn("day", F.to_date(F.timestamp_seconds("delivered_s")))
    )


# Tính thông tin từng chặng: thứ tự, chờ, xử lý, khoảng cách và phiên làm việc.
def build_legs(stops, session_gap_s=SESSION_GAP_S):
    # ever: toàn bộ lịch sử của tài xế. today: riêng từng ngày.
    ever = Window.partitionBy("courier_id").orderBy("delivered_s", "order_id")
    today = Window.partitionBy("courier_id", "day").orderBy("delivered_s", "order_id")
    # so_far: từ đầu ngày đến điểm hiện tại, dùng để cộng lũy kế.
    # batch: các đơn được một tài xế nhận cùng lúc.
    so_far = today.rowsBetween(Window.unboundedPreceding, 0)
    batch = Window.partitionBy("courier_id", "accepted_s")
    # Lúc tài xế rảnh: khi giao xong đơn trước, hoặc khi nhận đơn nếu muộn hơn.
    free_at = F.greatest("accepted_s", F.coalesce("previous_delivery_s", "accepted_s"))
    return (
        # F.lag lấy giá trị của dòng liền trước trong cùng cửa sổ.
        stops.withColumn("previous_delivery_s", F.lag("delivered_s").over(ever))
        .withColumn("duration_s", F.col("delivered_s") - F.col("accepted_s"))
        .withColumn("wait_s", free_at - F.col("accepted_s"))
        .withColumn("active_s", F.col("delivered_s") - free_at)
        .withColumn("accept_batch_size", F.count("*").over(batch))
        .withColumn("stop_no", F.row_number().over(today))
        .withColumn("gap_s", F.col("delivered_s") - F.lag("delivered_s").over(today))
        .withColumn("leg_km", F.when(
            F.col("address_ok") & F.lag("address_ok").over(today),
            distance_km(F.lag("lat").over(today), F.lag("lng").over(today), F.col("lat"), F.col("lng")),
        ))
        # Gaps and islands: nghỉ dài thì đánh dấu 1, cộng lũy kế các dấu này ra số thứ tự phiên.
        .withColumn("opens_session", (F.col("gap_s").isNull() | (F.col("gap_s") > session_gap_s)).cast("int"))
        .withColumn("session_no", F.sum("opens_session").over(so_far))
        .withColumn("gps_offset_km", F.when(
            F.col("address_ok") & F.col("delivery_gps_ok"),
            distance_km(F.col("lat"), F.col("lng"), F.col("delivery_gps_lat"), F.col("delivery_gps_lng")),
        ))
        .drop("previous_delivery_s")
    )


# Tổng hợp mỗi tài xế × ngày: số đơn, số phiên, quãng đường, tốc độ giao.
def build_courier_days(legs):
    # Chặng nằm trong phiên, không tính khoảng nghỉ dài.
    within = F.col("opens_session") == 0
    return (
        legs.groupBy("courier_id", "day").agg(
            F.count("*").alias("orders"), F.max("session_no").alias("sessions"),
            F.min("delivered_s").alias("first_delivery_s"), F.max("delivered_s").alias("last_delivery_s"),
            F.sum(F.when(within, F.col("gap_s")).otherwise(0)).alias("session_s"),
            F.count(F.when(within, 1)).alias("session_legs"),
            F.sum("leg_km").alias("route_km"),
        )
        # Mỗi phiên có số chặng ít hơn số đơn 1, nên tốc độ = số chặng / thời gian của các chặng.
        .withColumn("deliveries_per_hour", F.when(F.col("session_s") > 0, F.col("session_legs") * 3600 / F.col("session_s")))
    )


# Đổi giây sang phút.
def minutes(name):
    return F.col(name) / 60


# Tính các con số cho báo cáo: tổng thể, theo khu vực, theo vị trí trong ngày.
def summarize(legs, days):
    # Bộ chỉ số dùng chung cho mọi cách nhóm.
    parts = [
        F.count("*").alias("orders"), F.avg(minutes("duration_s")).alias("mean_duration"),
        F.avg(minutes("wait_s")).alias("mean_wait"), F.avg(minutes("active_s")).alias("mean_active"),
        F.percentile(minutes("duration_s"), F.lit(.5)).alias("p50_duration"),
        F.percentile(minutes("wait_s"), F.lit(.5)).alias("p50_wait"),
        F.percentile(minutes("active_s"), F.lit(.5)).alias("p50_active"),
        F.percentile(minutes("active_s"), F.lit(.9)).alias("p90_active"),
        # Tỷ trọng chờ tính trên tổng thời gian, vì các trung vị không cộng được với nhau.
        (F.sum("wait_s") / F.sum("duration_s")).alias("wait_share"),
    ]
    # Nhóm theo vị trí của đơn trong ngày làm việc.
    stop_band = F.when(F.col("stop_no") <= 5, "1-5").when(F.col("stop_no") <= 10, "6-10").when(
        F.col("stop_no") <= 20, "11-20").otherwise("21+")
    overall = legs.agg(
        *parts, F.countDistinct("courier_id").alias("couriers"),
        F.count(F.when(F.col("accept_batch_size") > 1, 1)).alias("batched_orders"),
        F.max("accept_batch_size").alias("largest_batch"),
        F.percentile(minutes("gap_s"), F.lit(.5)).alias("p50_gap"),
        F.percentile("leg_km", F.lit(.5)).alias("p50_leg_km"), F.percentile("leg_km", F.lit(.9)).alias("p90_leg_km"),
        F.percentile("gps_offset_km", F.lit(.5)).alias("p50_gps_offset_km"),
        F.percentile("gps_offset_km", F.lit(.95)).alias("p95_gps_offset_km"),
        F.count(F.when(~F.col("address_ok"), 1)).alias("bad_address"),
        F.count(F.when(~F.col("accept_gps_ok"), 1)).alias("bad_accept_gps"),
        F.count(F.when(~F.col("delivery_gps_ok"), 1)).alias("bad_delivery_gps"),
    ).first().asDict()
    daily = days.agg(
        F.count("*").alias("courier_days"), F.percentile("orders", F.lit(.5)).alias("p50_orders"),
        F.percentile("orders", F.lit(.9)).alias("p90_orders"), F.percentile("route_km", F.lit(.5)).alias("p50_route_km"),
        F.percentile("deliveries_per_hour", F.lit(.5)).alias("p50_deliveries_per_hour"), F.avg("sessions").alias("mean_sessions"),
    ).first().asDict()
    gaps = legs.where("gap_s IS NOT NULL")
    # Thử các ngưỡng nghỉ khác để biết lựa chọn 60 phút ảnh hưởng thế nào.
    sensitivity = {
        str(limit): gaps.agg(F.avg((F.col("gap_s") > limit * 60).cast("int"))).first()[0] for limit in (45, 60, 90)
    }
    return {
        "overall": overall, "courier_days": daily, "share_of_gaps_over_minutes": sensitivity,
        "regions": [row.asDict() for row in legs.groupBy("region_id").agg(*parts).orderBy(F.desc("orders")).collect()],
        "stop_bands": [row.asDict() for row in legs.groupBy(stop_band.alias("band")).agg(
            *parts, F.min("stop_no").alias("first")).orderBy("first").collect()],
    }


# Kiểm tra: không mất đơn, chờ + xử lý = thời lượng, không có phần nào âm.
def check(stops, legs, days):
    expected = stops.count()
    row = legs.agg(
        F.count("*").alias("legs"), F.countDistinct(*KEY).alias("orders"),
        F.count(F.when(F.col("wait_s") + F.col("active_s") != F.col("duration_s"), 1)).alias("split_mismatches"),
        F.count(F.when((F.col("wait_s") < 0) | (F.col("active_s") < 0), 1)).alias("negative_parts"),
    ).first().asDict()
    in_days = days.agg(F.sum("orders").alias("orders"), F.count("*").alias("days")).first()
    opened = legs.where("stop_no = 1").count()
    result = {"source_orders": expected, **row, "courier_day_orders": in_days.orders,
              "courier_days": in_days.days, "first_stops": opened}
    result["passed"] = (
        expected == row["legs"] == row["orders"] == in_days.orders and in_days.days == opened
        and row["split_mismatches"] == row["negative_parts"] == 0
    )
    return result


# Vẽ hai biểu đồ thanh chồng: chờ và xử lý, theo khu vực và theo vị trí trong ngày.
def figures(summary):
    import matplotlib.pyplot as plt

    def stacked(rows, labels, title, xlabel):
        figure, ax = plt.subplots(figsize=(8.5, 3.4), layout="constrained")
        waits, actives = [r["mean_wait"] for r in rows], [r["mean_active"] for r in rows]
        ax.barh(labels, waits, color="#c96a2b", edgecolor="white", linewidth=2, label="Waiting for courier's earlier stops", height=.62)
        ax.barh(labels, actives, left=waits, color="#0081a0", edgecolor="white", linewidth=2, label="Active on this order", height=.62)
        for y, (wait, active) in enumerate(zip(waits, actives, strict=True)):
            ax.text(wait / 2, y, f"{wait:.0f}", va="center", ha="center", fontsize=9, color="white")
            ax.text(wait + active + 3, y, f"{active:.0f} active, {wait + active:.0f} total", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(w + a for w, a in zip(waits, actives, strict=True)) * 1.3)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(xlabel)
        ax.spines[["top", "right"]].set_visible(False)
        figure.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=9)
        return figure

    regions, bands = summary["regions"], summary["stop_bands"]
    return {
        "lade_wait_by_region": stacked(
            regions, [f"Region {r['region_id']} (n={r['orders']:,})" for r in regions],
            "Mean delivery duration by region", "Minutes from acceptance to delivery"),
        "lade_wait_by_stop": stacked(
            bands, [f"Stop {r['band']} (n={r['orders']:,})" for r in bands],
            "Mean delivery duration by position in the courier's day", "Minutes from acceptance to delivery"),
    }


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
    try:
        stops = load_stops(spark).persist()
        build_legs(stops).coalesce(1).write.parquet((run / "legs").as_uri())
        # Đọc lại từ tệp đã ghi, để kiểm tra đúng dữ liệu người dùng sẽ nhận.
        legs = spark.read.parquet((run / "legs").as_uri())
        build_courier_days(legs).coalesce(1).write.parquet((run / "courier_days").as_uri())
        days = spark.read.parquet((run / "courier_days").as_uri())
        checks = check(stops, legs, days)
        print("CHECK", checks, flush=True)
        summary = {"session_gap_minutes": SESSION_GAP_S // 60, "checks": checks, **summarize(legs, days)}
        (run / "routes.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if not checks["passed"]:
            raise RuntimeError("Route tables do not reconcile with the source orders")
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in figures(summary).items():
            figure.savefig(args.figures_dir / f"{name}.png", dpi=150)
            plt.close(figure)
        print("ROUTES_OK", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
