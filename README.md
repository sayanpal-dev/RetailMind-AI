# RetailMind AI

RetailMind AI is an incremental end-to-end AI project developed by adding new machine learning, deep learning, computer vision, forecasting, NLP, and generative AI capabilities over successive development days.

The project evolves as a single codebase, allowing each new capability to build on or compare against previous experiments.

---

## Project Overview

| Day | Module | Key Technology |
|---|---|---|
| Day 1 | Customer Churn Baseline | Logistic Regression |
| Day 2 | Multi-Model Comparison | Decision Tree, Random Forest, SVM |
| Day 3 | Hyperparameter Tuning | GridSearchCV, Cross-Validation |
| Day 4 | Feature Engineering & Ensembles | PCA, Random Forest, XGBoost |
| Day 5 | Artificial Neural Network | TensorFlow / Keras |
| Day 6 | Fashion Image Classification | CNN, Fashion-MNIST |
| Day 7 | Transfer Learning & Object Detection | MobileNetV2, YOLO |
| Day 8 | Vision Explainability | Grad-CAM |
| Day 9 | Demand Forecasting | LSTM |
| Day 10 | Multi-Horizon Forecasting | LSTM, Attention |
| Day 11 | Synthetic Image Augmentation | Variational Autoencoder |
| Day 12 | Classical Sentiment Analysis | TF-IDF, Logistic Regression |
| Day 13 | Transformer Text Intelligence | DistilBERT |
| Day 14 | LLM Summaries & Support | Gemini LLM |
| Day 15 | Marketing Image Generation | Stable Diffusion |
| Day 16 | Product Variations & Promo Video | Img2Img, MP4 Generation |

---

# Phase 1: Customer Churn Intelligence

## Day 1: Customer Churn Baseline

### Objective

Build the first machine learning pipeline for predicting whether a telecom customer is likely to churn.

### Dataset

The Telco Customer Churn dataset is used.

The target variable represents:

- **No:** Customer does not churn
- **Yes:** Customer churns

### Workflow

1. Load the dataset using Pandas.
2. Inspect the data.
3. Handle missing or invalid values.
4. Remove unnecessary identifiers.
5. Separate features and target.
6. Preprocess numerical and categorical features.
7. Split data into training and testing sets.
8. Train the baseline classifier.
9. Evaluate model performance.
10. Save the trained pipeline using Joblib.

This establishes the baseline for later RetailMind experiments.

---

## Day 2: Multi-Model Comparison

### Objective

Compare multiple classification algorithms and determine which models are promising for churn prediction.

### Models

- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

### Results

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Decision Tree | 0.7289 | 0.4896 | 0.5053 | 0.6573 |
| SVM | 0.7913 | 0.6418 | 0.4840 | 0.7905 |
| Random Forest | 0.7779 | 0.6034 | 0.4759 | 0.8162 |

The models demonstrate different trade-offs between overall accuracy, precision, recall, and ranking performance.

---

## Day 3: Hyperparameter Tuning and Validation

### Objective

Improve the competing models using hyperparameter tuning and cross-validation.

### Techniques

- GridSearchCV
- Cross-validation
- Hyperparameter optimisation
- Bias and variance analysis
- Learning curves
- Train-validation gap analysis

### Tuned SVM

Best configuration:

- `C = 0.1`
- Linear kernel
- Balanced class weights
- Gamma = `scale`

Results:

- CV Training Recall: **0.8355**
- CV Validation Recall: **0.8355**
- Test Accuracy: **0.6941**
- Test Precision: **0.4575**
- Test Recall: **0.8209**
- Test F1: **0.5876**
- Test ROC-AUC: **0.8093**

### Tuned Random Forest

- CV Training Recall: **0.8237**
- CV Validation Recall: **0.8054**
- Test Accuracy: **0.7395**
- Test Recall: **0.7861**
- Test F1: **0.6157**
- Test ROC-AUC: **0.8391**

### Tuned Decision Tree

- CV Training Recall: **0.8249**
- CV Validation Recall: **0.7933**
- Test Accuracy: **0.7544**
- Test Recall: **0.7513**
- Test F1: **0.6189**
- Test ROC-AUC: **0.8375**

### Day 3 Champion

SVM was selected as the recall-focused champion.

Training and validation recall were both approximately **0.8355**, indicating a small generalization gap.

---

## Day 4: Feature Engineering and Ensemble Learning

### Objective

Improve churn prediction using engineered features, dimensionality reduction, and ensemble-learning approaches.

### Feature Engineering

Additional domain-oriented features include:

- Tenure groups
- Average monthly charges
- Charge differences
- Month-to-month contract flag
- Electronic payment flag
- Fibre optic service flag
- Automatic payment flag
- Number of subscribed services
- Security/support flags
- Senior customer relationship indicators

### Techniques

- Feature engineering
- PCA / feature reduction
- Random Forest
- XGBoost
- Comparison against the Day 3 champion

### Results

| Model | CV Validation Recall | Test Accuracy | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Day 3 Champion | 0.8355 | 0.6941 | 0.8209 | 0.5876 | 0.8093 |
| Random Forest + Features + PCA | 0.7385 | 0.7601 | 0.7353 | 0.6194 | 0.8343 |
| XGBoost + Features + PCA | 0.7244 | 0.7502 | 0.7166 | 0.6036 | 0.8330 |

### Conclusion

The feature-engineered ensemble models improved some metrics, particularly accuracy and ROC-AUC, but the Day 3 champion retained stronger churn recall.

The project therefore avoids selecting a more complicated model solely because it is more advanced.

---

## Day 5: Artificial Neural Network

### Objective

Introduce deep learning and determine whether an Artificial Neural Network improves upon the classical machine-learning champion.

### Architecture

The ANN uses:

- Normalised numerical inputs
- Dense hidden layers
- ReLU activation
- Dropout
- Sigmoid output
- Binary cross-entropy loss
- Adam optimiser
- Early stopping

The Sigmoid output provides a probability of customer churn.

### Early Stopping

Validation loss is monitored during training.

Training stops when validation performance ceases improving, helping reduce overfitting.

### ANN vs Classical Machine Learning

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Classical Champion | 0.6941 | 0.4575 | 0.8209 | 0.5876 | 0.8093 |
| ANN | ADD_RESULT | ADD_RESULT | ADD_RESULT | ADD_RESULT | ADD_RESULT |

### Conclusion

Deep learning is not automatically considered superior for structured tabular data.

The ANN should replace the classical champion only when actual evaluation demonstrates a meaningful benefit.

---

# Phase 2: Computer Vision

## Day 6: CNN Fashion Image Classification

### Objective

Add the first computer-vision capability to RetailMind AI using a Convolutional Neural Network.

### Dataset

Fashion-MNIST is used as the initial prototype.

Fashion-MNIST contains 10 classes:

1. T-shirt / top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

### CNN Pipeline

```text
Fashion-MNIST Image
        ↓
Normalisation
        ↓
Conv2D
        ↓
Batch Normalisation
        ↓
Max Pooling
        ↓
Conv2D
        ↓
Batch Normalisation
        ↓
Max Pooling
        ↓
Flatten
        ↓
Dense Layer
        ↓
Softmax
        ↓
Fashion Category
```

### Evaluation

- Training accuracy
- Validation accuracy
- Test accuracy
- Training loss
- Validation loss
- Confusion matrix
- Classification report

### Day 6 Result

**Test Accuracy:** `ADD_DAY6_ACCURACY`

### Generated Files

```text
models/fashion_mnist_cnn.keras
models/day6_fashion_mnist_results.csv
models/day6_fashion_mnist_confusion_matrix.csv
models/day6_fashion_mnist_history.csv
```

---

## Day 7: Transfer Learning and Object Detection

### Objective

Upgrade the computer-vision module using transfer learning and object detection.

### Transfer Learning

Day 7 uses MobileNetV2 pretrained on ImageNet as the visual feature extractor.

The pretrained network is initially frozen while a new classifier is trained for the project categories. Selected upper layers are subsequently fine-tuned using a smaller learning rate.

### Pipeline

```text
Product Image
      ↓
Image Augmentation
      ↓
MobileNetV2 Preprocessing
      ↓
Pretrained MobileNetV2
      ↓
Global Average Pooling
      ↓
Dropout
      ↓
Softmax
      ↓
Product Category
```

### Transfer-Learning Result

**Validation Accuracy:** `ADD_DAY7_TRANSFER_ACCURACY`

Results are stored in:

```text
models/day7_transfer_results.csv
```

### YOLO Object Detection

A pretrained Ultralytics YOLO model is used to locate objects within catalog images.

Object detection returns:

- Detected object class
- Confidence score
- Bounding-box coordinates
- Annotated image

### Retail Applications

- Automated catalog quality checks
- Detection of multiple objects
- Product and shelf analytics
- Catalog-image verification

### Running Day 7

```bash
python src/train_transfer_learning.py
python src/predict_transfer_learning.py "path/to/image.jpg"
python src/detect_products.py "path/to/image.jpg"
```

---

## Day 8: Grad-CAM Explainability

### Objective

Make the RetailMind product classifier explainable by identifying image regions that contribute strongly to its predictions.

### Approach

Day 8 reuses the Day 7 MobileNetV2 classifier. No new classifier is trained.

### Pipeline

```text
Product Image
      ↓
Day 7 Classifier
      ↓
Category Prediction
      ↓
Grad-CAM
      ↓
Heatmap
      ↓
Overlay on Original Image
      ↓
Explainable Prediction
```

### Output

For selected product images, the system produces:

- Predicted category
- Prediction confidence
- Grad-CAM heatmap
- Heatmap overlay

Generated examples are stored in:

```text
outputs/day8_gradcam/
```

### Running Day 8

```bash
python src/explain_product.py "path/to/product.jpg"
```

---

# Phase 3: Demand Forecasting

## Day 9: LSTM Demand Forecasting

### Objective

Forecast future store and product demand using an LSTM neural network.

Accurate forecasts can support inventory planning and reduce stockouts and overstock.

### Dataset

The Store Item Demand Forecasting dataset contains:

- Date
- Store ID
- Item ID
- Daily sales

The initial prototype forecasts demand for Store 1 and Item 1.

### Preprocessing

1. Load sales data with Pandas.
2. Select one store and item.
3. Sort and resample the sequence daily.
4. Scale sales using training-data limits.
5. Create 30-day look-back sequences.
6. Reserve the most recent 30 days for testing.

### Architecture

```text
30-Day Sales Sequence
        ↓
LSTM (32 units)
        ↓
Dropout
        ↓
LSTM (16 units)
        ↓
Dropout
        ↓
Dense Layer
        ↓
Predicted Demand
```

### Evaluation

- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error
- Actual vs predicted demand

Lower MAE and RMSE indicate better forecasting performance.

### Results

- **MAE:** `ADD_DAY9_MAE`
- **RMSE:** `ADD_DAY9_RMSE`

### Running Day 9

```bash
python src/train_lstm_demand.py
python src/forecast_demand.py
```

---

## Day 10: Multi-Horizon Forecasting with Attention

### Objective

Upgrade demand forecasting from single-step prediction to multi-horizon forecasting with attention.

### Sequence Setup

- **Input:** 30 historical days
- **Output:** 7 future days

### Architecture

```text
30-Day History
      ↓
LSTM Sequence Encoder
      ↓
Temporal Attention
      ↓
Dense Forecast Decoder
      ↓
Day +1 ... Day +7
```

### Attention

Temporal attention assigns different weights to positions in the historical sequence.

The attention visualization is stored in:

```text
outputs/day10_attention.svg
```

### Evaluation

MAE and RMSE are evaluated separately for:

- Day +1
- Day +2
- Day +3
- Day +4
- Day +5
- Day +6
- Day +7

Overall MAE and RMSE are also calculated.

### Running Day 10

```bash
python src/train_day10_seq2seq.py
python src/forecast_day10.py
python src/visualize_day10_attention.py
```

---

# Phase 4: Generative Vision

## Day 11: Synthetic Product Image Augmentation

### Objective

Improve representation of under-represented fashion categories using synthetic image generation.

### Approach

A Variational Autoencoder (VAE) is trained on real images from a selected under-represented category.

### Architecture

```text
Real Product Images
        ↓
Convolutional Encoder
        ↓
Latent Representation
        ↓
Variational Sampling
        ↓
Convolutional Decoder
        ↓
Synthetic Product Images
```

### Quality Review

Generated images are manually reviewed before being incorporated into training data.

Poor or unrealistic outputs should be removed.

### Augmentation

Approved synthetic images are added to real category images.

The classifier can then be retrained to compare performance before and after augmentation.

### Running Day 11

```bash
python src/prepare_day11_category.py
python src/train_day11_vae.py
python src/generate_day11_images.py
python src/evaluate_day11_augmentation.py
```

---

# Phase 5: NLP and Language Intelligence

## Day 12: Classical Review Sentiment Analysis

### Objective

Build a classical NLP baseline that classifies Amazon product reviews as positive or negative.

### Text Processing

- Lowercasing
- URL removal
- HTML removal
- Noise and punctuation removal
- NLTK tokenization
- Stopword removal
- Porter stemming
- Preservation of important negation words

### Feature Extraction

TF-IDF converts review text into numerical features.

Both unigrams and bigrams are included.

### Model

Logistic Regression is used as the classical sentiment classifier.

### Evaluation

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

### Product Insights

The strongest positive and negative terms are extracted from Logistic Regression coefficients.

### Generated Files

```text
models/day12_sentiment_pipeline.joblib
models/day12_results.csv
models/day12_informative_terms.csv
```

### Running Day 12

```bash
python src/day12_train_sentiment.py
python src/day12_predict_sentiment.py "Excellent product and great value"
```

---

## Day 13: Transformers and BERT Text Intelligence

### Objective

Upgrade the Day 12 classical NLP baseline using pretrained Transformer models and add support-ticket routing.

### Sentiment Classification

```text
Amazon Review
      ↓
DistilBERT Tokenizer
      ↓
Input IDs + Attention Mask
      ↓
Pretrained DistilBERT
      ↓
Classification Head
      ↓
Positive / Negative
```

The resulting Transformer model is compared against the Day 12 TF-IDF baseline.

### Support-Ticket Routing

The second classifier routes support text into:

- Delivery
- Refund
- Product Issue
- General Feedback

Initial ticket labels are weakly generated using keyword rules because a separately labeled support-ticket dataset is unavailable.

### Why BERT?

Unlike TF-IDF, Transformer representations use surrounding context when representing tokens.

BERT therefore provides contextual language representations at the cost of higher computational requirements.

### Running Day 13

```bash
python src/train_bert_sentiment.py
python src/train_bert_ticket_router.py
python src/predict_day13.py sentiment "Excellent product"
python src/predict_day13.py ticket "My package is late"
```

---

## Day 14: LLM Review Summaries and Support Assistant

### Objective

Add LLM-powered review summarization and conversational customer support.

### Review Summarization

Reviews are processed in batches and summarized into:

- Overall sentiment
- Common positive themes
- Common negative themes
- Recurring issues
- Recommended business actions

Generated outputs:

```text
outputs/day14/review_summary.txt
outputs/day14/summary_details.csv
```

### Customer-Support Assistant

The assistant answers questions using:

- Product information
- Return/refund policy
- Delivery information
- Conversation history

The assistant is instructed not to invent unavailable policy or product information.

### Security

The Gemini API key is stored in the `GEMINI_API_KEY` environment variable.

The real `.env` file is excluded from GitHub.

### Running Day 14

```bash
python src/day14_summarize_reviews.py
python src/day14_support_chatbot.py
python src/day14_run.py
```

---

# Phase 6: Creative Generative AI

## Day 15: Stable Diffusion Marketing Images

### Objective

Generate retail marketing visuals using a pretrained Stable Diffusion pipeline.

### Inputs

Prompts are constructed from:

- Product name
- Category
- Visual style
- Setting
- Brand colors
- Campaign

### Negative Prompting

Negative prompts discourage:

- Poor-quality output
- Blur
- Distortion
- Duplicate products
- Watermarks
- Unreadable text
- Cluttered backgrounds

### Reproducibility

Each generated asset records:

- Prompt
- Negative prompt
- Seed
- Guidance scale
- Inference steps
- Output path

### Model

Stable Diffusion v1.5 is used through Hugging Face Diffusers.

The diffusion model is pretrained and is not trained from scratch.

### Generated Files

```text
models/day15_prompt_library.csv
models/day15_generation_results.csv
outputs/day15_marketing/
```

### Running Day 15

```bash
python src/day15_prompt_library.py
python src/day15_generate_campaign.py
python src/day15_run.py
```

### Retail Applications

- Product campaign concepts
- Social-media creatives
- Seasonal product imagery
- Marketing mockups
- Creative experimentation

Generated images require human review before public use.

---

## Day 16: Image Variations and Promotional Video

### Objective

Extend the creative module with controlled image-to-image product variations and promotional video generation.

### Input

A real catalog product image is used as the starting image.

### Image-to-Image Generation

Stable Diffusion Img2Img generates variations while remaining conditioned on the catalog image.

Three configurations explore:

- Low strength for greater product fidelity
- Medium strength for balanced variation
- High strength for stronger reinterpretation

Guidance scale controls the influence of the marketing prompt.

### Reproducibility

Each variation records:

- Prompt
- Negative prompt
- Strength
- Guidance scale
- Seed
- Inference steps
- Output path

### Asset Curation

Variations are reviewed for:

- Product fidelity
- Realistic shapes and materials
- Brand consistency
- Background quality
- Absence of unwanted text or watermarks

Poor variations are removed before video generation.

### Promotional Video

Approved images are assembled into an MP4 containing:

- Subtle zoom animation
- Crossfade transitions
- H.264 encoding
- 512 × 512 output

### Generated Files

```text
models/day16_variation_results.csv
outputs/day16/variations/
outputs/day16/retailmind_promo.mp4
```

### Running Day 16

```bash
python src/day16_generate_variations.py
python src/day16_create_video.py
python src/day16_run.py
```

---

# Project Structure

```text
RetailMind-AI/
│
├── data/
│   └── Project datasets and metadata
│
├── src/
│   └── Day-by-day implementation modules
│
├── notebooks/
│   └── Experimental and demonstration notebooks
│
├── models/
│   └── Trained models, metrics and model metadata
│
├── reports/
│   └── Evaluation reports and figures
│
├── outputs/
│   └── Grad-CAM images, synthetic images,
│       marketing images and promotional videos
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- XGBoost
- TensorFlow
- Keras
- PyTorch
- Hugging Face Transformers
- Hugging Face Diffusers
- NLTK
- Ultralytics YOLO
- Gemini API
- Pillow
- ImageIO

---

# Techniques Demonstrated

## Machine Learning

- Data preprocessing
- Categorical encoding
- Feature scaling
- Logistic Regression
- Decision Trees
- Random Forest
- Support Vector Machines
- GridSearchCV
- Cross-validation
- Hyperparameter tuning
- Feature engineering
- PCA
- Bagging
- Boosting
- XGBoost

## Deep Learning

- Artificial Neural Networks
- CNNs
- RNN/LSTM
- Dropout
- Early stopping
- Transfer learning
- Temporal attention
- Variational Autoencoders

## Computer Vision

- Image classification
- Object detection
- MobileNetV2
- YOLO
- Grad-CAM
- Image augmentation

## NLP

- Tokenization
- Stopword removal
- Stemming
- TF-IDF
- Sentiment analysis
- BERT / DistilBERT
- Support-ticket routing

## Generative AI

- Variational Autoencoders
- LLM summarization
- Conversational support
- Prompt engineering
- Stable Diffusion
- Negative prompting
- Image-to-image generation
- Promotional video generation

---

# Running the Project

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Each increment can then be executed through its corresponding source files under:

```text
src/
```

---

# Current Progress

| Phase | Days | Capability | Status |
|---|---|---|---|
| Customer Intelligence | 1–5 | Churn Prediction | Completed |
| Computer Vision | 6–8 | Classification, Detection, Explainability | Completed |
| Demand Intelligence | 9–10 | LSTM + Attention Forecasting | Completed |
| Generative Vision | 11 | Synthetic Data Augmentation | Completed |
| NLP & Language Intelligence | 12–14 | Sentiment, BERT, LLM Support | Completed |
| Creative Generative AI | 15–16 | Diffusion Images + Promo Video | Completed / In Progress |

---

# Key Learning

RetailMind AI demonstrates an incremental AI-development workflow:

```text
Classical ML
    ↓
Model Comparison
    ↓
Hyperparameter Tuning
    ↓
Feature Engineering
    ↓
Deep Learning
    ↓
Computer Vision
    ↓
Transfer Learning
    ↓
Explainable AI
    ↓
Time-Series Forecasting
    ↓
Attention
    ↓
Generative Models
    ↓
Classical NLP
    ↓
Transformers
    ↓
LLMs
    ↓
Diffusion Models
    ↓
Creative AI
```

Rather than treating each day as an independent exercise, every increment contributes a new capability to the same **RetailMind AI** platform.
