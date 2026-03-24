from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassifier
import yaml
import logging
import os

# Dynamic Hadoop Bug Fix for Windows
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_model():
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    import os
    os.makedirs("data/checkpoints", exist_ok=True)

    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("AirQualityTraining") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .config("mapreduce.fileoutputcommitter.algorithm.version", "2") \
        .getOrCreate()
        
    spark.sparkContext.setLogLevel("WARN")
    
    # Auto-save checkpoints during ML training to prevent failures and cache intermediate trees
    spark.sparkContext.setCheckpointDir("data/checkpoints")

    # Assuming features are saved in a specific parquet file from the features step
    featured_path = "data/processed/air_quality_features.parquet"
    model_path = config["model"]["path"]
    
    logging.info(f"Reading featured data from {featured_path}")
    
    try:
        df = spark.read.parquet(featured_path)
    except Exception as e:
        logging.error(f"Failed to read data: {str(e)}. Make sure to run src/features.py first.")
        spark.stop()
        return

    # Train / Test Split
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    logging.info(f"Train data count: {train_df.count()}, Test data count: {test_df.count()}")

    logging.info("Initializing Random Forest Classifier...")
    
    rf = RandomForestClassifier(
        featuresCol="features",
        labelCol="label",
        numTrees=config["model"]["num_trees"],
        maxDepth=config["model"]["max_depth"],
        featureSubsetStrategy="auto",
        checkpointInterval=10,
        seed=42
    )

    logging.info("Training Model...")
    rf_model = rf.fit(train_df)

    logging.info(f"Saving model to {model_path}...")
    import shutil
    import os
    if os.path.exists(model_path):
        shutil.rmtree(model_path, ignore_errors=True)
        
    try:
        # Overwrite if exists
        rf_model.write().overwrite().save(model_path)
        logging.info("Model training successfully completed!")
    except Exception as e:
        logging.error(f"Spark final output failed due to Windows rename lock: {e}")
        fallback_path = model_path + "_safe"
        logging.info(f"Retrying save to fallback path securely: {fallback_path}")
        rf_model.write().overwrite().save(fallback_path)
        logging.info("Model successfully saved to fallback path! (You may need to update your app to point to this new path)")
    
    # Save the test set for evaluation later to ensure consistency 
    # Or evaluate.py can just re-split (with same seed). Here we will just re-split in evaluate.py.

    spark.stop()

if __name__ == "__main__":
    train_model()
