from pyspark.sql import SparkSession
import pyspark.sql.functions as F
import time

# Ghi nhận thời gian bắt đầu
start_time = time.time()

# 1. KHỞI TẠO SPARK SESSION KẾT NỐI VỚI CLUSTER
spark = SparkSession.builder \
    .appName("NYCTaxi_Distributed_Analysis_All_Data") \
    .master("spark://spark-master:7077") \
    .config("spark.executor.memory", "2g") \
    .config("spark.cores.max", "4") \
    .getOrCreate()

# 2. ĐỌC DỮ LIỆU (Lazy Evaluation)
# Thay vì chỉ định 1 file, ta chỉ định đường dẫn đến thư mục chứa nhiều file parquet
# Spark sẽ tự động quét và coi tất cả các file trong đó là một DataFrame duy nhất [cite: 103, 105]
data_path = "/opt/spark/data/*.parquet" # Đường dẫn này sẽ đọc TẤT CẢ các file .parquet trong thư mục /opt/spark/data
sdf = spark.read.parquet(data_path)

# 3. LÀM SẠCH VÀ BIẾN ĐỔI (Transformations)
sdf_cleaned = sdf.filter(
    (F.col("total_amount") > 0) & 
    (F.col("tpep_dropoff_datetime") > F.col("tpep_pickup_datetime"))
).withColumn(
    "trip_duration_mins",
    (F.col("tpep_dropoff_datetime").cast("long") - 
     F.col("tpep_pickup_datetime").cast("long")) / 60
).withColumn(
    "pickup_hour", 
    F.hour("tpep_pickup_datetime")
)

# 4. TỔNG HỢP DỮ LIỆU (Aggregation)
hourly_stats = sdf_cleaned.groupBy("pickup_hour").agg(
    F.round(F.mean("total_amount"), 2).alias("avg_revenue"),
    F.round(F.mean("trip_duration_mins"), 2).alias("avg_duration"),
    F.count("*").alias("total_trips")
).orderBy("pickup_hour")

# 5. THỰC THI (Action)
# Khi gọi Action .show(), Spark Master sẽ chia tải việc đọc hàng chục file 
# cho các Worker xử lý song song [cite: 54, 122, 123]
print("Kết quả phân tích tổng hợp từ toàn bộ thư mục data:")
hourly_stats.show(24)

# Ghi nhận thời gian kết thúc
end_time = time.time()
print(f"\nThời gian xử lý tổng cộng: {end_time - start_time:.2f} giây")

spark.stop()