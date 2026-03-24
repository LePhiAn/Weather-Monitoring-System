from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import yaml
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def evaluate_model():
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("AirQualityEvaluation") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .getOrCreate()
        
    spark.sparkContext.setLogLevel("WARN")

    featured_path = "data/processed/air_quality_features.parquet"
    model_path = config["model"]["path"]

    logging.info(f"Loading test data from {featured_path}")
    try:
        df = spark.read.parquet(featured_path)
    except Exception as e:
        logging.error(f"Failed to load data: {str(e)}")
        spark.stop()
        return

    # To be consistent with train.py, reproduce the exact train/test split.
    _, test_df = df.randomSplit([0.8, 0.2], seed=42)

    logging.info(f"Test data size: {test_df.count()} records.")

    logging.info(f"Loading model from {model_path}")
    try:
        rf_model = RandomForestClassificationModel.load(model_path)
    except Exception as e:
        logging.error(f"Failed to load model: {str(e)}")
        spark.stop()
        return

    logging.info("Running predictions...")
    predictions = rf_model.transform(test_df)

    evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")

    accuracy = evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})
    precision = evaluator.evaluate(predictions, {evaluator.metricName: "weightedPrecision"})
    recall = evaluator.evaluate(predictions, {evaluator.metricName: "weightedRecall"})

    logging.info(f"Model Evaluation Metrics:")
    logging.info(f"Accuracy:  {accuracy:.4f}")
    logging.info(f"Precision: {precision:.4f}")
    logging.info(f"Recall:    {recall:.4f}")

    logging.info("Confusion Matrix:")
    
    # Calculate confusion matrix using PySpark RDDs given that MulticlassMetrics is natively in RDD API
    from pyspark.mllib.evaluation import MulticlassMetrics
    
    # Needs to be RDD of (prediction, label)
    predictionAndLabels = predictions.select("prediction", "label").rdd.map(lambda r: (float(r[0]), float(r[1])))
    
    metrics = MulticlassMetrics(predictionAndLabels)
    confusion_matrix = metrics.confusionMatrix().toArray()
    
    print("\nConfusion Matrix:")
    print(confusion_matrix)
    print("\n")

    logging.info("Model evaluation complete.")
    spark.stop()

if __name__ == "__main__":
    evaluate_model()
