/*
 * ============================================================================
 * SMART FACTORY PREDICTIVE MAINTENANCE - END-TO-END APACHE SPARK PIPELINE
 * ============================================================================
 * Team Members : Raghad Alhulwah (444200453), Danah Alaskar (444200365)
 * Supervisor   : Dr. Majdah Alshehri — King Saud University (IT Department)
 * Tech Stack   : Apache Spark (Core RDDs, Spark SQL, Spark MLlib) & Scala
 *
 * How to run in spark-shell:
 *   1. Place 'ai_smart_manufacturing_predictive_maintenance.csv' in your working directory.
 *   2. Launch spark-shell and execute: :load PredictiveMaintenance_Pipeline.scala
 * ============================================================================
 */

import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.{StringIndexer, VectorAssembler, MinMaxScaler}
import org.apache.spark.ml.linalg.Vector
import org.apache.spark.ml.classification.RandomForestClassifier
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator

spark.sparkContext.setLogLevel("WARN")

// ============================================================================
// PHASE 2: DATA PREPROCESSING (Cleaning, Integration, Reduction, Transformation)
// ============================================================================
println("\n================ PHASE 2: DATA PREPROCESSING ================")

// 2.1 Load Raw Telemetry Dataset
val rawDF = spark.read.option("header", "true").option("inferSchema", "true").csv("ai_smart_manufacturing_predictive_maintenance.csv")

// 2.2 Data Cleaning (Null removal, deduplication, and physical bounds validation)
val cleanedDF = rawDF.na.drop().dropDuplicates("monitoring_id").filter($"temperature_c" >= -20.0 && $"temperature_c" <= 150.0).filter($"pressure_bar" >= 0.0 && $"rotational_speed_rpm" >= 0.0)

// 2.3 Data Integration (Left Outer Join with Factory Regional Metadata)
val factoryMetadata = Seq(
  ("F001", "Region_A"),
  ("F002", "Region_B"),
  ("F003", "Region_C")
).toDF("factory_id", "region_code")

val integratedDF = cleanedDF.join(factoryMetadata, Seq("factory_id"), "left_outer")

// 2.4 Data Reduction (Core Feature Selection & Machine-Level Aggregation)
val reducedDF = integratedDF.select(
  $"machine_id",
  $"timestamp",
  $"temperature_c",
  $"vibration_mm_s",
  $"pressure_bar",
  $"failure_type"
)

val machineSummaryDF = integratedDF.groupBy("machine_id").agg(
  avg("temperature_c").as("avg_temp"),
  max("vibration_mm_s").as("max_vibration"),
  avg("machine_health_score").as("avg_health_score")
)

// 2.5 Data Transformation (Timestamp Parsing, Indexing, Vector Assembly & MinMax Scaling)
val timeDF = reducedDF.withColumn("timestamp_parsed", to_timestamp($"timestamp", "yyyy-MM-dd HH:mm:ss"))

val indexer = new StringIndexer().setInputCol("failure_type").setOutputCol("failure_type_indexed").setHandleInvalid("keep")
val encodedDF = indexer.fit(timeDF).transform(timeDF)

val assembler = new VectorAssembler().setInputCols(Array("temperature_c", "vibration_mm_s", "pressure_bar")).setOutputCol("unscaled_features")
val assembledDF = assembler.transform(encodedDF)

val scaler = new MinMaxScaler().setInputCol("unscaled_features").setOutputCol("scaled_features")
val finalDF = scaler.fit(assembledDF).transform(assembledDF).cache()

finalDF.printSchema()
finalDF.show(5, truncate = false)


// ============================================================================
// PHASE 3: CORE RDD OPERATIONS (10 Transformations & 10 Actions)
// ============================================================================
println("\n================ PHASE 3: CORE RDD OPERATIONS ================")

val baseRDD = finalDF.rdd

// --- 10 LAZY TRANSFORMATIONS ---
// T1. map: Extract (machine_id, failure_type_indexed, scaled_features array)
val mappedRDD = baseRDD.map { row =>
  val machineId = row.getAs[String]("machine_id")
  val label = row.getAs[Double]("failure_type_indexed")
  val features = row.getAs[Vector]("scaled_features").toArray
  (machineId, label, features)
}

// T2. filter: Isolate actual machine failure events (label > 0.0)
val failuresRDD = mappedRDD.filter(_._2 > 0.0)

// T3. map (Pair RDD): Create (label, 1) key-value pairs
val labelPairsRDD = mappedRDD.map(r => (r._2, 1))

// T4. reduceByKey: Count records per failure class
val classCountsRDD = labelPairsRDD.reduceByKey(_ + _)

// T5. groupByKey: Group feature vectors by failure class index
val groupedByClassRDD = mappedRDD.map(r => (r._2, r._3)).groupByKey()

// T6. mapValues: Count elements within each grouped failure class
val groupSizesRDD = groupedByClassRDD.mapValues(_.size)

// T7. distinct: Extract unique failure class indices
val distinctClassesRDD = mappedRDD.map(_._2).distinct()

// T8. sortBy: Sort telemetry records descending by scaled temperature (feature_0)
val sortedByTempRDD = mappedRDD.sortBy(_._3(0), ascending = false)

// T9. sample: Deterministic 10% sample for baseline validation
val sampledRDD = mappedRDD.sample(withReplacement = false, fraction = 0.1, seed = 42L)

// T10. union: Combine isolated failures with sampled baseline records
val combinedRDD = failuresRDD.union(sampledRDD)

// --- 10 EAGER ACTIONS ---
println(s"1. count(): Total ML-Ready Records = ${mappedRDD.count()}")
println(s"2. first(): First Record = Machine: ${mappedRDD.first()._1}, Label: ${mappedRDD.first()._2}")
println("3. take(3): Top 3 Highest Scaled Temperatures:")
sortedByTempRDD.take(3).foreach(r => println(s"   Machine: ${r._1}, Label: ${r._2}, Temp Scaled: ${r._3(0)}"))
println("4. collect(): Class Distribution (Label -> Count):")
classCountsRDD.collect().sortBy(_._1).foreach(println)
println(s"5. top(3): Highest Class Indices = ${distinctClassesRDD.top(3).mkString(", ")}")
println(s"6. reduce(): Sum of All Failure Class Indices = ${mappedRDD.map(_._2).reduce(_ + _)}")
println(s"7. countByKey(): Count for Class 0.0 (Normal) = ${labelPairsRDD.countByKey()(0.0)}")
println(s"8. takeOrdered(3): Lowest Scaled Temperatures = ${mappedRDD.map(_._3(0)).takeOrdered(3).mkString(", ")}")
println("9. foreach(): Unique Indexed Classes:")
distinctClassesRDD.foreach(c => println(s"   $c"))

// Note: Ensure output directory does not already exist before re-running
val outputPath = "preprocessed_failures_subset"
failuresRDD.map(r => s"${r._1},${r._2},${r._3.mkString(",")}").saveAsTextFile(outputPath)
println(s"10. saveAsTextFile(): Failures subset saved to ./$outputPath")


// ============================================================================
// PHASE 4: SPARK SQL OPERATIONS (10+ Analytical Queries)
// ============================================================================
println("\n================ PHASE 4: SPARK SQL OPERATIONS ================")

val sqlReadyDF = finalDF.withColumn("scaled_features_str", $"scaled_features".cast("string")).withColumn("timestamp_parsed", $"timestamp_parsed".cast("string"))

sqlReadyDF.createOrReplaceTempView("telemetry")

// Query 1: Records per Machine
val query1 = spark.sql("""
  SELECT machine_id, COUNT(*) AS record_count
  FROM telemetry
  GROUP BY machine_id
  ORDER BY record_count DESC
""")

// Query 2: Failure Rate per Machine
val query2 = spark.sql("""
  SELECT
    machine_id,
    COUNT(*) AS total_records,
    SUM(CASE WHEN failure_type_indexed > 0 THEN 1 ELSE 0 END) AS failure_count,
    ROUND(100.0 * SUM(CASE WHEN failure_type_indexed > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS failure_rate
  FROM telemetry
  GROUP BY machine_id
  HAVING COUNT(*) >= 10
  ORDER BY failure_rate DESC
""")

// Query 3: Daily Failure Trends
val query3 = spark.sql("""
  SELECT
    SUBSTR(timestamp_parsed, 1, 10) AS failure_date,
    COUNT(*) AS failure_count
  FROM telemetry
  WHERE failure_type_indexed > 0
  GROUP BY SUBSTR(timestamp_parsed, 1, 10)
  ORDER BY failure_date
""")

// Query 4: Hourly Failure Rate
val query4 = spark.sql("""
  SELECT
    SUBSTR(timestamp_parsed, 12, 2) AS event_hour,
    COUNT(*) AS total_records,
    SUM(CASE WHEN failure_type_indexed > 0 THEN 1 ELSE 0 END) AS failure_count,
    ROUND(100.0 * SUM(CASE WHEN failure_type_indexed > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS failure_rate
  FROM telemetry
  GROUP BY SUBSTR(timestamp_parsed, 12, 2)
  ORDER BY event_hour
""")

// Query 5: Average Scaled Features by Failure Type
val query5 = spark.sql("""
  SELECT
    failure_type_indexed,
    ROUND(AVG(CAST(SPLIT(SUBSTR(scaled_features_str, 2, LENGTH(scaled_features_str) - 2), ',')[0] AS DOUBLE)), 4) AS avg_feature_0,
    ROUND(AVG(CAST(SPLIT(SUBSTR(scaled_features_str, 2, LENGTH(scaled_features_str) - 2), ',')[1] AS DOUBLE)), 4) AS avg_feature_1,
    ROUND(AVG(CAST(SPLIT(SUBSTR(scaled_features_str, 2, LENGTH(scaled_features_str) - 2), ',')[2] AS DOUBLE)), 4) AS avg_feature_2
  FROM telemetry
  GROUP BY failure_type_indexed
  ORDER BY failure_type_indexed
""")

// Query 6: Average Scaled Temperature by Machine
val query6 = spark.sql("""
  SELECT
    machine_id,
    ROUND(AVG(CAST(SPLIT(SUBSTR(scaled_features_str, 2, LENGTH(scaled_features_str) - 2), ',')[0] AS DOUBLE)), 4) AS avg_temperature
  FROM telemetry
  GROUP BY machine_id
  ORDER BY avg_temperature DESC
""")

// Query 7: Machine Status Diversity
val query7 = spark.sql("""
  SELECT
    machine_id,
    COUNT(DISTINCT failure_type_indexed) AS distinct_status_count
  FROM telemetry
  GROUP BY machine_id
  ORDER BY distinct_status_count DESC
""")

// Query 8: Machines with Multiple Failure Types
val query8 = spark.sql("""
  SELECT machine_id, failure_types_count
  FROM (
    SELECT machine_id, COUNT(DISTINCT failure_type_indexed) AS failure_types_count
    FROM telemetry
    WHERE failure_type_indexed > 0
    GROUP BY machine_id
  ) t
  WHERE failure_types_count > 1
  ORDER BY failure_types_count DESC
""")

// Query 9: Failure Rate by Scaled Temperature Range
val query9 = spark.sql("""
  SELECT
    CASE
      WHEN CAST(SPLIT(SUBSTR(scaled_features_str, 2, LENGTH(scaled_features_str) - 2), ',')[0] AS DOUBLE) < 0.33 THEN 'Low'
      WHEN CAST(SPLIT(SUBSTR(scaled_features_str, 2, LENGTH(scaled_features_str) - 2), ',')[0] AS DOUBLE) <= 0.66 THEN 'Medium'
      ELSE 'High'
    END AS temperature_range,
    COUNT(*) AS total_records,
    SUM(CASE WHEN failure_type_indexed > 0 THEN 1 ELSE 0 END) AS failure_count,
    ROUND(100.0 * SUM(CASE WHEN failure_type_indexed > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS failure_rate
  FROM telemetry
  GROUP BY
    CASE
      WHEN CAST(SPLIT(SUBSTR(scaled_features_str, 2, LENGTH(scaled_features_str) - 2), ',')[0] AS DOUBLE) < 0.33 THEN 'Low'
      WHEN CAST(SPLIT(SUBSTR(scaled_features_str, 2, LENGTH(scaled_features_str) - 2), ',')[0] AS DOUBLE) <= 0.66 THEN 'Medium'
      ELSE 'High'
    END
  ORDER BY temperature_range
""")

// Query 10: Minimum and Maximum Scaled Temperature by Failure Type
val query10 = spark.sql("""
  SELECT
    failure_type_indexed,
    ROUND(MIN(CAST(SPLIT(SUBSTR(scaled_features_str, 2, LENGTH(scaled_features_str) - 2), ',')[0] AS DOUBLE)), 4) AS min_temperature,
    ROUND(MAX(CAST(SPLIT(SUBSTR(scaled_features_str, 2, LENGTH(scaled_features_str) - 2), ',')[0] AS DOUBLE)), 4) AS max_temperature
  FROM telemetry
  GROUP BY failure_type_indexed
  ORDER BY failure_type_indexed
""")

println("\n--- 1. Records per Machine ---")
query1.show(10, false)
println("\n--- 2. Failure Rate per Machine ---")
query2.show(10, false)
println("\n--- 3. Daily Failure Trends ---")
query3.show(20, false)
println("\n--- 4. Hourly Failure Rate ---")
query4.show(24, false)
println("\n--- 5. Average Features by Failure Type ---")
query5.show(20, false)
println("\n--- 6. Average Temperature by Machine ---")
query6.show(10, false)
println("\n--- 7. Machine Status Diversity ---")
query7.show(10, false)
println("\n--- 8. Machines with Multiple Failure Types ---")
query8.show(10, false)
println("\n--- 9. Failure Rate by Temperature Range ---")
query9.show(10, false)
println("\n--- 10. Min & Max Temperature by Failure Type ---")
query10.show(10, false)


// ============================================================================
// PHASE 5: MACHINE LEARNING OPERATIONS (Class-Weighted Random Forest)
// ============================================================================
println("\n================ PHASE 5: MACHINE LEARNING OPERATIONS ================")

// 5.1 Address Severe Class Imbalance (98.53% Normal vs 1.47% Failures) via Inverse Class Weights
val totalCount = finalDF.count().toDouble
val classCounts = finalDF.groupBy("failure_type_indexed").count().collect()
val numClasses = classCounts.length
val weightMap = classCounts.map(r => (r.getDouble(0), totalCount / (numClasses * r.getLong(1)))).toMap
val weightUDF = udf((label: Double) => weightMap.getOrElse(label, 1.0))
val mlDataDF = finalDF.withColumn("classWeight", weightUDF($"failure_type_indexed"))

// 5.2 Train-Test Split (80% Training, 20% Testing)
val Array(trainingData, testData) = mlDataDF.randomSplit(Array(0.8, 0.2), seed = 42L)
println(s"\nTraining Records: ${trainingData.count()} | Testing Records: ${testData.count()}")

// 5.3 Configure & Train Random Forest Classifier
val rf = new RandomForestClassifier().setLabelCol("failure_type_indexed").setFeaturesCol("scaled_features").setWeightCol("classWeight").setNumTrees(50).setMaxDepth(10).setSeed(42L)

val rfModel = rf.fit(trainingData)

// 5.4 Generate Predictions on Unseen Test Set
val predictions = rfModel.transform(testData)
println("\n=== SAMPLE PREDICTIONS ===")
predictions.select("machine_id", "failure_type", "failure_type_indexed", "prediction").show(10, truncate = false)

// 5.5 Evaluate Overall Performance Metrics
val evaluator = new MulticlassClassificationEvaluator().setLabelCol("failure_type_indexed").setPredictionCol("prediction")

val accuracy = evaluator.setMetricName("accuracy").evaluate(predictions)
val f1 = evaluator.setMetricName("f1").evaluate(predictions)
val weightedPrecision = evaluator.setMetricName("weightedPrecision").evaluate(predictions)
val weightedRecall = evaluator.setMetricName("weightedRecall").evaluate(predictions)

println("\n=== OVERALL MODEL PERFORMANCE ===")
println(f"Accuracy           : ${accuracy * 100}%.2f%%")
println(f"Weighted F1-Score  : ${f1 * 100}%.2f%%")
println(f"Weighted Precision : ${weightedPrecision * 100}%.2f%%")
println(f"Weighted Recall    : ${weightedRecall * 100}%.2f%%")

// 5.6 Feature Importance Analysis
val featureNames = Array("temperature_c", "vibration_mm_s", "pressure_bar")
val importances = rfModel.featureImportances.toArray
println("\n=== FEATURE IMPORTANCES ===")
featureNames.zip(importances).foreach { case (name, imp) =>
  println(f"$name%-18s : ${imp * 100}%.2f%%")
}

// 5.7 Multiclass Confusion Matrix (Actual vs. Predicted)
println("\n=== CONFUSION MATRIX (Actual vs. Predicted) ===")
predictions.groupBy("failure_type_indexed", "failure_type").pivot("prediction").count().na.fill(0).orderBy("failure_type_indexed").show(false)

println("\n================ PIPELINE EXECUTION COMPLETE ================")
