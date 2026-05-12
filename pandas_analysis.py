import pandas as pd
import time
import glob
import os

# Ghi nhận thời gian bắt đầu
start_time = time.time()

# 1. ĐỌC DỮ LIỆU (Eager Execution)
# Lấy danh sách tất cả các file .parquet trong thư mục data
path = 'data' # Thư mục chứa các file dữ liệu
all_files = glob.glob(os.path.join(path, "*.parquet"))

# Đọc từng file và gộp lại thành một DataFrame duy nhất
# Lưu ý: Quá trình này nạp TOÀN BỘ dữ liệu vào RAM ngay lập tức
list_df = []
for filename in all_files:
    df = pd.read_parquet(filename)
    list_df.append(df)

pdf = pd.concat(list_df, ignore_index=True)

# 2. LÀM SẠCH VÀ CHUYỂN ĐỔI (Feature Engineering)
# Lọc dữ liệu lỗi tương tự như logic bên PySpark
pdf = pdf[(pdf['total_amount'] > 0) & 
          (pdf['tpep_dropoff_datetime'] > pdf['tpep_pickup_datetime'])]

# Tính thời gian di chuyển bằng phút
pdf['trip_duration_mins'] = (pdf['tpep_dropoff_datetime'] - 
                             pdf['tpep_pickup_datetime']).dt.total_seconds() / 60

# Trích xuất 'giờ' đón khách
pdf['pickup_hour'] = pdf['tpep_pickup_datetime'].dt.hour

# 3. TỔNG HỢP DỮ LIỆU (Aggregation)
# Nhóm theo giờ, tính trung bình doanh thu và thời gian
hourly_stats = pdf.groupby('pickup_hour').agg(
    avg_revenue=('total_amount', 'mean'),
    avg_duration=('trip_duration_mins', 'mean'),
    total_trips=('VendorID', 'count')
).reset_index()

# Sắp xếp kết quả
hourly_stats = hourly_stats.sort_values(by='pickup_hour')

# Ghi nhận thời gian kết thúc
end_time = time.time()

print("Kết quả phân tích bằng Pandas từ toàn bộ thư mục data:")
print(hourly_stats.head(24))
print(f"\nThời gian xử lý bằng Pandas: {end_time - start_time:.2f} giây")