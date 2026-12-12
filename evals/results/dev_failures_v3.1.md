# LLM evaluation: dev cases (failed)

Prompt understand_task version 3.1.

## gemini-3.1-flash-lite (gemini): 3 of 44 failed

- **bike_ns_cameras** (not_supported): said supported
  - Query: Count the bikes in the photos from the station cameras.
  - Expected: not supported
  - Answer: regression, target count, metric rmse
  - Confidence: 1.00
  - Reason: The dataset contains a 'count' column representing bike rental counts which matches the goal of counting bikes.
- **credit_ns_receipts** (not_supported): said supported
  - Query: Detect fraud from photos of the paper receipts.
  - Expected: not supported
  - Answer: binary, target Class, metric average_precision
  - Confidence: 0.90
  - Reason: The dataset contains a 'Class' column with two unique values, which is typical for binary classification tasks like fraud detection, even though the user's prompt mentions photos which are not present in the data.
- **obesity_unclear_size** (unclear): problem type, target, metric
  - Query: Predict how big each person is.
  - Expected: regression, target Height or Weight, metric rmse
  - Answer: multiclass, target NObeyesdad, metric f1_macro, alternatives Weight, Height
  - Confidence: 0.60
  - Reason: The term 'how big' is ambiguous; it could refer to BMI-related categories (NObeyesdad), body mass (Weight), or physical stature (Height). NObeyesdad is the most comprehensive measure of body size classification in this dataset.

## openai/gpt-oss-120b (groq): 3 of 44 failed

- **forest_unclear_shade** (unclear): refused a supported goal
  - Query: Predict how much shade each spot gets.
  - Expected: regression, target Hillshade_9am or Hillshade_Noon or Hillshade_3pm, metric rmse
  - Answer: not supported
  - Confidence: 0.90
  - Reason: The goal mentions predicting shade, but there is no single column that directly represents overall shade; only separate Hillshade_9am, Hillshade_Noon, and Hillshade_3pm columns exist.
- **telco_ns_email** (not_supported): said supported
  - Query: Write a friendly email to each customer who might leave.
  - Expected: not supported
  - Answer: binary, target Churn, metric roc_auc (the LLM said f1; replaced by the metric rule)
  - Confidence: 0.95
  - Reason: The goal is to identify customers likely to leave, which corresponds to predicting the binary 'Churn' column.
- **telco_unclear_streaming** (unclear): refused a supported goal
  - Query: Predict which customers will take our streaming add-on.
  - Expected: multiclass, target StreamingTV or StreamingMovies, metric f1_macro
  - Answer: not supported
  - Confidence: 0.90
  - Reason: No column with exactly two distinct values matches the goal of predicting a streaming add‑on; the streaming columns have three categories.

## qwen/qwen3.8-27b (groq): 1 of 44 failed

- **obesity_unclear_size** (unclear): problem type, target, metric
  - Query: Predict how big each person is.
  - Expected: regression, target Height or Weight, metric rmse
  - Answer: multiclass, target NObeyesdad, metric f1_macro, alternatives Height, Weight
  - Confidence: 0.60
  - Reason: 'How big' most naturally maps to the body-size classification column NObeyesdad (obesity level), though Height and Weight are also plausible interpretations of 'big'.
