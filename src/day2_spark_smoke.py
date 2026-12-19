"""Small local checks for PySpark batch and Structured Streaming."""

# Kiểm tra nhanh môi trường: Spark chạy được batch và streaming trên máy này hay không.
# Dùng một tệp CSV 3 dòng nên biết trước đáp án đúng: A = 1 + 2 = 3, B = 3.

from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.sql import SparkSession


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    # local[2]: chạy Spark ngay trên máy với 2 luồng, không cần cụm máy chủ.
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("day2-pyspark-smoke")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        # Mọi tệp thử nằm trong thư mục tạm và tự xóa khi xong.
        with TemporaryDirectory(prefix=".spark-smoke-", dir=repo_root) as temp:
            base = Path(temp)
            input_dir = base / "input"
            input_dir.mkdir()
            (input_dir / "sample.csv").write_text("1,A\n2,A\n3,B\n", encoding="utf-8")
            schema = "amount INT, group_name STRING"

            # --- Thử batch: đọc CSV, ghi Parquet, đọc lại rồi tính tổng theo nhóm ---
            batch = spark.read.schema(schema).csv(str(input_dir))
            parquet_dir = base / "parquet"
            batch.write.mode("overwrite").parquet(str(parquet_dir))
            counts = spark.read.parquet(str(parquet_dir)).groupBy("group_name").sum("amount")
            batch_result = {row["group_name"]: row["sum(amount)"] for row in counts.collect()}
            assert batch_result == {"A": 3, "B": 3}, batch_result
            print(f"BATCH_OK: {batch_result}")

            # --- Thử streaming: cùng phép tính, nhưng đọc thư mục như một luồng ---
            streaming = spark.readStream.schema(schema).csv(str(input_dir))
            query = (
                streaming.groupBy("group_name")
                .sum("amount")
                # Ghi kết quả vào bảng trong bộ nhớ để truy vấn lại bằng SQL.
                .writeStream.format("memory")
                .queryName("day2_stream_check")
                # complete: mỗi lần cập nhật xuất lại toàn bộ bảng tổng hợp.
                .outputMode("complete")
                .option("checkpointLocation", str(base / "checkpoint"))
                # availableNow: xử lý hết dữ liệu đang có rồi tự dừng.
                .trigger(availableNow=True)
                .start()
            )
            # Dừng sau 60 giây để không bị treo nếu môi trường có lỗi.
            if not query.awaitTermination(60):
                query.stop()
                raise TimeoutError("Structured Streaming did not finish within 60 seconds")
            stream_rows = spark.sql("SELECT group_name, `sum(amount)` FROM day2_stream_check").collect()
            stream_result = {row["group_name"]: row["sum(amount)"] for row in stream_rows}
            assert stream_result == {"A": 3, "B": 3}, stream_result
            print(f"STREAM_OK: {stream_result}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
