"""Per-order Spark state. Input rows are handled in recorded arrival order."""

# Xử lý trạng thái từng đơn trong streaming.
# Spark gọi update_order cho mỗi đơn có sự kiện mới và giữ trạng thái của đơn giữa các micro-batch.

import pandas as pd
from pyspark.sql.streaming.state import GroupStateTimeout

# EVENT: cấu trúc sự kiện vào. STATE: phần Spark ghi nhớ cho mỗi đơn. OUT: dòng kết quả ra.
# event_s là giờ sự kiện xảy ra, seq là thứ tự sự kiện đến hệ thống.
EVENT = "city string, order_id long, region_id long, kind string, event_s long, seq long"
STATE = "region_id long, accepted_s long, delivered_s long"
OUT = (
    "city string, order_id long, region_id long, seq long, accepted_s long, "
    "delivered_s long, status string, outcome string"
)
COLUMNS = ["city", "order_id", "region_id", "seq", "accepted_s", "delivered_s", "status", "outcome"]


# Cập nhật một đơn. Mỗi sự kiện nhận một kết luận (outcome):
#   applied   - áp dụng bình thường
#   duplicate - trùng sự kiện đã có, không đổi trạng thái
#   buffered  - "đã giao" đến trước "đã nhận", giữ lại chờ ghép
#   conflict  - mâu thuẫn với dữ liệu đã có, bỏ qua
def update_order(key, pieces, state):
    city, order_id = key
    # Lấy trạng thái đã lưu. Đơn mới thì chưa có gì.
    region, accepted, delivered = state.get if state.exists else (None, None, None)
    rows = []
    # Một đơn có thể có nhiều sự kiện trong cùng micro-batch. Xử lý theo thứ tự đến.
    for event in pd.concat(pieces, ignore_index=True).sort_values("seq").itertuples(index=False):
        current_region, event_s = int(event.region_id), int(event.event_s)
        outcome = "applied"
        # Một đơn không thể đổi khu vực.
        if region is not None and region != current_region:
            outcome = "conflict"
        elif event.kind == "accepted":
            if accepted is not None:
                outcome = "duplicate" if accepted == event_s else "conflict"
            elif delivered is not None and delivered < event_s:
                outcome = "conflict"
            else:
                accepted = event_s
        elif event.kind == "delivered":
            if delivered is not None:
                outcome = "duplicate" if delivered == event_s else "conflict"
            elif accepted is not None and event_s < accepted:
                outcome = "conflict"
            else:
                delivered = event_s
                if accepted is None:
                    outcome = "buffered"
        else:
            raise ValueError(f"Unknown event kind: {event.kind}")
        if region is None:
            region = current_region
        # Suy ra trạng thái từ hai mốc thời gian đang có.
        status = "awaiting_acceptance" if accepted is None else "in_transit" if delivered is None else "delivered"
        rows.append((str(city), int(order_id), region, int(event.seq), accepted, delivered, status, outcome))
    # Lưu lại để dùng ở micro-batch sau.
    state.update((region, accepted, delivered))
    output = pd.DataFrame(rows, columns=COLUMNS)
    # Int64 của pandas cho phép giá trị trống. Kiểu int thường thì không.
    for column in ("accepted_s", "delivered_s"):
        output[column] = pd.array([row[COLUMNS.index(column)] for row in rows], dtype="Int64")
    yield output


# Nhóm luồng theo đơn và áp dụng update_order.
# NoTimeout: giữ trạng thái mãi. Luồng chạy liên tục thật sự cần quy tắc xóa trạng thái cũ.
def transition_stream(frame):
    return frame.groupBy("city", "order_id").applyInPandasWithState(
        update_order, OUT, STATE, "Update", GroupStateTimeout.NoTimeout
    )

