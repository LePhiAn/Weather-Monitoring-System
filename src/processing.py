from pyspark.sql import SparkSession
from pyspark.sql.functions import col, hour, dayofweek, month, to_timestamp, year
import yaml
import logging
import os

# Dynamic Hadoop Bug Fix for Windows
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def process_data():
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Initialize Spark Session
    # Using 4g driver memory to handle potential large data overhead locally
    spark = SparkSession.builder \
        .appName("AirQualityProcessing") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")

    raw_path = config["data"]["raw_path"]
    processed_path = config["data"]["processed_path"]

    logging.info(f"Reading raw data from {raw_path}")
    
    try:
        # Read CSV with headers and infer schema
        df = spark.read.csv(raw_path, header=True, inferSchema=True)
    except Exception as e:
        logging.error(f"Failed to read CSV: {str(e)}")
        spark.stop()
        return

    # Count before cleaning
    initial_count = df.count()
    logging.info(f"Initial row count: {initial_count}")

    # Process rules: 
    # 1. Filter out noise: value <= 0 or value > 1000
    # 2. Extract hour, day_of_week, month from date_utc
    # 3. Handle missing values: dropna()

    logging.info("Cleaning and transforming data...")

    # Type casting to ensure correct comparisons
    df = df.withColumn("value", col("value").cast("float"))
    
    # Filter valid range for sensor values
    cleaned_df = df.filter((col("value") > 0) & (col("value") <= 1000))

    # Convert date_utc string to timestamp type
    # For dayofweek in PySpark: 1 = Sunday, 2 = Monday, ..., 7 = Saturday
    cleaned_df = cleaned_df.withColumn("timestamp_utc", to_timestamp("date_utc")) \
                           .withColumn("hour", hour("timestamp_utc")) \
                           .withColumn("day_of_week", dayofweek("timestamp_utc")) \
                           .withColumn("month", month("timestamp_utc")) \
                           .withColumn("year", year("timestamp_utc"))

    # Drop intermediate timestamp column if preferred, but it might be useful.
    # We will keep it but drop NA specifically on feature cols.
    
    required_cols = ["location", "parameter", "value", "unit", "latitude", "longitude", "hour", "day_of_week", "month"]
    
    # Check if we have all necessary columns before dropping na
    for c in required_cols:
        if c not in cleaned_df.columns:
             logging.error(f"Missing required column {c} in dataframe")
             spark.stop()
             return

    # Drop nulls across critical columns required for training
    final_df = cleaned_df.dropna(subset=required_cols)

    final_count = final_df.count()
    logging.info(f"Final row count after cleaning: {final_count} (Dropped {initial_count - final_count} rows)")

    logging.info(f"Writing processed data safely to temp folder first...")
    import os
    import shutil
    
    # Safe overwrite: write to a temporary directory first. 
    # If the process is halted or fails, the existing processed_path is not lost.
    temp_path = processed_path + "_temp"
    
    try:
        final_df.write.mode("overwrite").parquet(temp_path)
        
        # If successfully written to temp_path, replace the old data
        if os.path.exists(processed_path):
            shutil.rmtree(processed_path, ignore_errors=True)
        os.rename(temp_path, processed_path)
        
        logging.info(f"Successfully saved data to {processed_path}")
        logging.info("Data Processing complete!")
    except Exception as e:
        logging.error(f"Failed to write data (Error: {e}). Your original data in {processed_path} is kept safe.")
        if os.path.exists(temp_path):
            shutil.rmtree(temp_path, ignore_errors=True)
    spark.stop()

if __name__ == "__main__":
    process_data()
