from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import VectorAssembler, StringIndexer
import yaml
import logging
import os

# Dynamic Hadoop Bug Fix for Windows
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def feature_engineering():
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("AirQualityFeatureEng") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .getOrCreate()
        
    spark.sparkContext.setLogLevel("WARN")

    processed_path = config["data"]["processed_path"]
    featured_path = "data/processed/air_quality_features.parquet" # adding an intermediate step
    
    # Store this back to config memory or just use hardcode path for this project.
    
    logging.info(f"Reading processed data from {processed_path}")
    df = spark.read.parquet(processed_path)
    
    # 1. Labeling based on QCVN 05:2023/BTNMT
    # PM2.5 < 25 -> Good => 0.0
    # 25 <= PM2.5 <= 50 -> Moderate => 1.0
    # > 50 -> Poor => 2.0
    
    # Create categorical column
    df = df.withColumn("aqi_level",
        when(col("value") < 25, "Good")
        .when((col("value") >= 25) & (col("value") <= 50), "Moderate")
        .otherwise("Poor")
    )
    
    # Needs to create a numerical `label` column for Spark ML
    # Although StringIndexer dynamically maps, we want to ensure order: Good:0, Moderate:1, Poor:2 or simply rely on model predictability
    # Using `when` mapped directly to numerical 'label'
    df = df.withColumn("label",
        when(col("value") < 25, 0.0)
        .when((col("value") >= 25) & (col("value") <= 50), 1.0)
        .otherwise(2.0)
    )

    logging.info("Assembling features...")

    # Define feature columns
    # Re-map latitude and longitude using vector assembler 
    # value is considered value_raw in the README but was saved as 'value'
    # Wait, the Readme wants 'value_raw' inside the feature array. 
    # But 'value' IS the PM2.5 value, which intrinsically defines the label!
    # If we include 'value' in the features to predict 'aqi_level' derived from 'value', the model will have 100% accuracy and overfit instantly.
    # To strictly follow instructions: 'feature columns: latitude, longitude, value_raw, hour, day_of_week, month'.
    # We will include 'value' as 'value_raw'
    
    df = df.withColumnRenamed("value", "value_raw")

    # Cast to ensure appropriate numeric types
    for c in ["latitude", "longitude", "value_raw", "hour", "day_of_week", "month"]:
        df = df.withColumn(c, col(c).cast("double"))

    feature_cols = ["latitude", "longitude", "value_raw", "hour", "day_of_week", "month"]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

    # Drop nulls that may have snuck in via casting
    df = df.dropna(subset=feature_cols)

    featured_df = assembler.transform(df)

    logging.info(f"Writing featured data to {featured_path}")
    featured_df.write.mode("overwrite").parquet(featured_path)

    logging.info("Feature Engineering complete!")
    spark.stop()

if __name__ == "__main__":
    feature_engineering()
