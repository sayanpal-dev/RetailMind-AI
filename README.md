# RetailMind AI

RetailMind AI is an incremental end-to-end AI platform developed by adding new machine learning, deep learning, computer vision, forecasting, NLP, generative AI, multimodal search, and RAG capabilities over successive development days.

Each increment remains part of the same RetailMind AI repository so that later modules can reuse datasets, trained models, vector stores, and functionality developed in earlier stages.

---

## Project Overview

| Day | Module | Key Technologies |
|---|---|---|
| Day 1 | Customer Churn Baseline | Pandas, Logistic Regression |
| Day 2 | Multi-Model Comparison | Decision Tree, Random Forest, SVM |
| Day 3 | Hyperparameter Tuning | GridSearchCV, Cross-Validation |
| Day 4 | Feature Engineering & Ensembles | PCA, Random Forest, XGBoost |
| Day 5 | Artificial Neural Network | TensorFlow, Keras |
| Day 6 | Fashion Image Classification | CNN, Fashion-MNIST |
| Day 7 | Transfer Learning & Object Detection | MobileNetV2, YOLO |
| Day 8 | Vision Explainability | Grad-CAM |
| Day 9 | Demand Forecasting | LSTM |
| Day 10 | Multi-Horizon Forecasting | LSTM, Attention |
| Day 11 | Synthetic Image Augmentation | Variational Autoencoder |
| Day 12 | Classical Sentiment Analysis | NLTK, TF-IDF, Logistic Regression |
| Day 13 | Transformer Text Intelligence | DistilBERT |
| Day 14 | LLM Summaries & Support | Gemini LLM |
| Day 15 | Marketing Image Generation | Stable Diffusion |
| Day 16 | Product Variations & Promo Video | Img2Img, ImageIO |
| Day 17 | Voice & Multimodal Search | Hugging Face TTS, CLIP |
| Day 18 | Semantic Knowledge Base | Sentence Transformers, FAISS |
| Day 19 | Grounded RAG Assistant | LangChain, FAISS, Gemini |
| Day 20 | RAG Evaluation | Faithfulness, Grounding, Retrieval Evaluation |
| Day 21 | Tool-Calling Retail Assistant | Gemini Function Calling, Order & Inventory Tools |
| Day 22 | Multi-Agent Orchestration | LangGraph, Supervisor, Shared State |

---

# Day 1: Customer Churn Baseline

## Objective

Build the first machine learning pipeline for predicting whether a telecom customer is likely to churn.

## Dataset

Telco Customer Churn dataset.

Target:

- **No:** Customer does not churn
- **Yes:** Customer churns

## Workflow

1. Load customer data using Pandas.
2. Inspect missing values and data types.
3. Clean invalid values.
4. Remove unnecessary identifiers.
5. Separate features and target.
6. Encode categorical variables.
7. Scale numerical features.
8. Split data into training and testing sets.
9. Train Logistic Regression.
10. Evaluate the classifier.
11. Save the complete pipeline using Joblib.

## Evaluation

The baseline is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

The resulting model establishes the reference point for later churn experiments.

---

# Day 2: Multi-Model Comparison

## Objective

Compare multiple classification algorithms using the same churn dataset and preprocessing.

## Models

- Decision Tree
- Random Forest
- Support Vector Machine

## Results

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Decision Tree | 0.7289 | 0.4896 | 0.5053 | 0.6573 |
| SVM | 0.7913 | 0.6418 | 0.4840 | 0.7905 |
| Random Forest | 0.7779 | 0.6034 | 0.4759 | 0.8162 |

## Model Selection

Because RetailMind is particularly interested in identifying customers who actually churn, recall is an important model-selection metric alongside overall classification performance.

---

# Day 3: Hyperparameter Tuning and Validation

## Objective

Improve the Day 2 models and verify that their performance generalizes beyond one train-test split.

## Techniques

- GridSearchCV
- Cross-validation
- Hyperparameter tuning
- Learning curves
- Bias-variance analysis
- Train-validation gap analysis

## SVM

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

## Random Forest

- CV Training Recall: **0.8237**
- CV Validation Recall: **0.8054**
- Test Accuracy: **0.7395**
- Test Recall: **0.7861**
- Test F1: **0.6157**
- Test ROC-AUC: **0.8391**

## Decision Tree

- CV Training Recall: **0.8249**
- CV Validation Recall: **0.7933**
- Test Accuracy: **0.7544**
- Test Recall: **0.7513**
- Test F1: **0.6189**
- Test ROC-AUC: **0.8375**

## Champion

SVM was selected as the recall-focused champion.

The training and validation recall were both approximately **0.8355**, indicating a small generalization gap.

---

# Day 4: Feature Engineering and Ensemble Learning

## Objective

Improve churn prediction using engineered customer features, dimensionality reduction, and ensemble-learning models.

## Feature Engineering

Features explored include:

- Tenure groups
- Charge-related features
- Contract indicators
- Electronic-payment indicators
- Fibre-optic-service indicators
- Automatic-payment indicators
- Number of subscribed services
- Security/support indicators
- Customer relationship indicators

## Models and Techniques

- PCA
- Random Forest
- XGBoost

## Results

| Model | CV Validation Recall | Test Accuracy | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Day 3 Champion | 0.8355 | 0.6941 | 0.8209 | 0.5876 | 0.8093 |
| Random Forest + Features + PCA | 0.7385 | 0.7601 | 0.7353 | 0.6194 | 0.8343 |
| XGBoost + Features + PCA | 0.7244 | 0.7502 | 0.7166 | 0.6036 | 0.8330 |

The more complex models improved some evaluation metrics but did not outperform the Day 3 champion on churn recall.

---

# Day 5: Artificial Neural Network

## Objective

Introduce deep learning and determine whether an ANN improves upon the classical churn models.

## Architecture

```text
Preprocessed Customer Features
          ↓
Dense Layer
          ↓
ReLU
          ↓
Dropout
          ↓
Dense Layers
          ↓
Sigmoid
          ↓
Churn Probability
```

## Training

The ANN uses:

- TensorFlow / Keras
- ReLU activation
- Dropout
- Sigmoid output
- Binary cross-entropy loss
- Adam optimizer
- Early stopping

## Comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Classical Champion | 0.6941 | 0.4575 | 0.8209 | 0.5876 | 0.8093 |
| ANN | ADD_RESULT | ADD_RESULT | ADD_RESULT | ADD_RESULT | ADD_RESULT |

The ANN is retained only if actual evaluation demonstrates a meaningful improvement.

---

# Day 6: CNN Fashion Image Classification

## Objective

Introduce computer vision by classifying fashion images using a Convolutional Neural Network.

## Dataset

Fashion-MNIST.

The dataset contains ten categories:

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

## Pipeline

```text
Fashion Image
      ↓
Normalization
      ↓
Conv2D
      ↓
Batch Normalization
      ↓
Max Pooling
      ↓
Conv2D
      ↓
Max Pooling
      ↓
Flatten
      ↓
Dense
      ↓
Softmax
      ↓
Fashion Category
```

## Evaluation

- Training accuracy
- Validation accuracy
- Test accuracy
- Training loss
- Validation loss
- Confusion matrix
- Classification report

## Generated Files

```text
models/fashion_mnist_cnn.keras
models/day6_fashion_mnist_results.csv
models/day6_fashion_mnist_confusion_matrix.csv
models/day6_fashion_mnist_history.csv
```

---

# Day 7: Transfer Learning and Object Detection

## Objective

Move from Fashion-MNIST to real fashion-product images and introduce pretrained computer-vision models.

## Dataset

Myntra Fashion Product Images:

```text
data/myntradataset/
├── images/
└── styles.csv
```

## Transfer Learning

MobileNetV2 pretrained on ImageNet is used as a feature extractor.

```text
Real Product Image
       ↓
Image Augmentation
       ↓
MobileNetV2
       ↓
Global Average Pooling
       ↓
Dropout
       ↓
Softmax
       ↓
Product Category
```

The pretrained network is initially frozen while the classification head is trained.

Selected upper layers are subsequently fine-tuned using a smaller learning rate.

## Object Detection

A pretrained YOLO model is used to detect objects.

YOLO returns:

- Object class
- Confidence score
- Bounding-box coordinates
- Annotated image

## Main Source Files

```text
src/prepare_day7_data.py
src/train_transfer_learning.py
src/predict_transfer_learning.py
src/detect_products.py
```

---

# Day 8: Grad-CAM Explainability

## Objective

Explain which image regions contribute strongly to product-classification predictions.

## Approach

Day 8 reuses the Day 7 transfer-learning classifier.

No new classifier is trained.

## Pipeline

```text
Product Image
      ↓
MobileNetV2 Classifier
      ↓
Prediction
      ↓
Gradients
      ↓
Grad-CAM
      ↓
Heatmap
      ↓
Overlay on Original Image
```

## Main Source Files

```text
src/gradcam.py
src/explain_product.py
```

## Output

Generated explainability images are stored under:

```text
outputs/day8_gradcam/
```

Each output presents the original product image and the Grad-CAM heatmap overlay.

---

# Day 9: LSTM Demand Forecasting

## Objective

Forecast future product demand using historical daily sales.

## Dataset

Store Item Demand Forecasting dataset.

Fields include:

- Date
- Store ID
- Item ID
- Daily sales

## Pipeline

```text
Historical Daily Sales
         ↓
30-Day Look-Back Window
         ↓
LSTM
         ↓
Dense Regression Output
         ↓
Future Demand
```

## Evaluation

The model is evaluated using:

- MAE
- RMSE
- Actual vs predicted demand

Lower MAE and RMSE indicate better forecasting performance.

## Forecast

The trained LSTM also generates a recursive seven-day future demand forecast.

## Main Source Files

```text
src/train_lstm_demand.py
src/forecast_demand.py
```

---

# Day 10: Multi-Horizon Forecasting with Attention

## Objective

Extend Day 9 from one-step forecasting to multi-horizon demand forecasting.

## Sequence Configuration

- Input: **30 historical days**
- Output: **7 future days**

## Architecture

```text
30-Day Sales History
         ↓
LSTM Sequence Encoder
         ↓
Temporal Attention
         ↓
Dense Forecast Decoder
         ↓
Day +1 ... Day +7
```

## Attention

Attention assigns different weights to historical positions used to form the forecast representation.

The resulting attention weights can be visualized to inspect which historical positions receive more model focus.

## Evaluation

MAE and RMSE are measured at each forecast horizon and across the complete seven-day forecast.

## Generated Outputs

```text
models/day10_results.csv
models/day10_forecast.csv
models/day10_attention_weights.csv
outputs/day10_attention.svg
```

---

# Day 11: Synthetic Product Image Augmentation

## Objective

Use generative modelling to improve representation of an under-represented fashion-product category.

## Model

A Variational Autoencoder is used.

## Pipeline

```text
Rare-Category Images
        ↓
Convolutional Encoder
        ↓
Latent Distribution
        ↓
Variational Sampling
        ↓
Convolutional Decoder
        ↓
Synthetic Product Images
```

## Quality Review

Generated images are manually inspected.

Unrealistic or low-quality samples should be removed before augmentation.

## Augmentation

Approved synthetic samples are combined with the real images of the selected category.

The intended experiment compares classifier performance before and after synthetic augmentation.

## Generated Files

```text
models/day11_vae_encoder.keras
models/day11_vae_decoder.keras
models/day11_results.csv
outputs/day11_synthetic/
```

---

# Day 12: Classical Review Sentiment Analysis

## Objective

Classify Amazon product reviews as positive or negative and establish a classical NLP baseline.

## Text Processing

- Lowercasing
- URL removal
- HTML removal
- Noise removal
- NLTK tokenization
- Stopword removal
- Porter stemming
- Negation preservation

## Pipeline

```text
Customer Review
      ↓
Text Cleaning
      ↓
TF-IDF
      ↓
Logistic Regression
      ↓
Positive / Negative
```

## Evaluation

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

## Product Insights

Logistic Regression coefficients are inspected to identify terms strongly associated with positive and negative sentiment.

## Main Source Files

```text
src/day12_review_preprocessing.py
src/day12_train_sentiment.py
src/day12_predict_sentiment.py
```

## Generated Files

```text
models/day12_sentiment_pipeline.joblib
models/day12_results.csv
models/day12_informative_terms.csv
```

---

# Day 13: Transformers and BERT Text Intelligence

## Objective

Upgrade the classical Day 12 text pipeline using pretrained contextual language models.

## Sentiment Classification

DistilBERT is fine-tuned to classify customer reviews.

```text
Customer Review
      ↓
DistilBERT Tokenizer
      ↓
Input IDs + Attention Mask
      ↓
DistilBERT
      ↓
Classification Head
      ↓
Positive / Negative
```

## Baseline Comparison

BERT-based sentiment performance is compared against the Day 12:

```text
TF-IDF + Logistic Regression
```

baseline.

## Support-Ticket Routing

A second Transformer classifier routes support text into:

- Delivery
- Refund
- Product Issue
- General Feedback

Per-class precision, recall, and F1 can be used to inspect routing quality.

---

# Day 14: LLM Review Summaries and Support Assistant

## Objective

Introduce LLM-powered review summarization and conversational customer support.

## Review Summarization

Customer reviews are summarized into:

- Overall sentiment
- Positive themes
- Negative themes
- Recurring issues
- Recommended business actions

## Customer-Support Assistant

The assistant uses:

- Product information
- Store/support policy
- Delivery information
- Conversation history

## Grounding

The assistant is instructed to answer from supplied product and policy information rather than inventing unsupported details.

## Security

The Gemini API key is stored outside source code using:

```text
GEMINI_API_KEY
```

The real `.env` file is excluded from GitHub.

## Generated Outputs

```text
outputs/day14/review_summary.txt
outputs/day14/summary_details.csv
```

---

# Day 15: Stable Diffusion Marketing Images

## Objective

Generate product-marketing concepts using a pretrained diffusion model.

## Prompt Inputs

- Product name
- Category
- Visual style
- Setting
- Brand colors
- Campaign

## Generation Pipeline

```text
Product Metadata
       ↓
Prompt Template
       ↓
Positive + Negative Prompt
       ↓
Stable Diffusion
       ↓
Marketing Image
```

## Reproducibility

Each generation records:

- Prompt
- Negative prompt
- Seed
- Guidance scale
- Inference steps
- Output path

## Generated Files

```text
models/day15_prompt_library.csv
models/day15_generation_results.csv
outputs/day15_marketing/
```

Generated assets require human review before campaign use.

---

# Day 16: Image Variations and Promotional Video

## Objective

Generate controlled variations of a product image and assemble approved images into a short promotional video.

## Image-to-Image Generation

A real catalog image is used as the starting point.

Different combinations of:

- Strength
- Guidance scale

control how much the generated image changes relative to the original.

## Pipeline

```text
Catalog Product Image
        ↓
Stable Diffusion Img2Img
        ↓
Controlled Product Variations
        ↓
Manual Curation
        ↓
Zoom + Crossfade Frames
        ↓
H.264 MP4
```

## Generated Files

```text
models/day16_variation_results.csv
outputs/day16/variations/
outputs/day16/retailmind_promo.mp4
```

---

# Day 17: Voice and Multimodal Product Search

## Objective

Add natural-language visual search, image-based search, and voice responses.

## CLIP

CLIP places visual and textual information into a shared embedding space.

## Text-to-Image Search

```text
"black sports shoes"
        ↓
CLIP Text Encoder
        ↓
Query Embedding
        ↓
Similarity Search
        ↓
Matching Product Images
```

## Image-to-Image Search

```text
Query Product Image
        ↓
CLIP Image Encoder
        ↓
Image Embedding
        ↓
Similarity Search
        ↓
Visually Similar Products
```

## Voice Support

```text
RetailMind Reply
       ↓
Hugging Face TTS
       ↓
Audio
       ↓
WAV Voice Response
```

## Main Source Files

```text
src/day17_clip_search.py
src/day17_tts.py
```

## Generated Artifacts

```text
models/day17_clip_embeddings.pt
models/day17_clip_catalog.csv
outputs/day17/
```

---

# Day 18: Semantic Knowledge Base

## Objective

Turn RetailMind product and policy information into a persistent semantic-search knowledge base.

## Knowledge Sources

- Product catalog metadata
- Product information
- Store policies
- Return/refund policies
- FAQ-style support content

## Pipeline

```text
RetailMind Documents
        ↓
Chunking
        ↓
Sentence Transformer
        ↓
Vector Embeddings
        ↓
FAISS
        ↓
Persistent Semantic Knowledge Base
```

## Semantic Search

A customer or staff query is embedded using the same Sentence Transformer.

FAISS returns the nearest document vectors.

```text
Query
   ↓
Query Embedding
   ↓
FAISS Similarity Search
   ↓
Top-K Relevant Passages
```

## Main Source Files

```text
src/day18_build_vectorstore.py
src/day18_search.py
```

## Generated Store

```text
models/day18_faiss/
├── index.faiss
└── index.pkl
```

This persistent vector store becomes the retrieval layer used by subsequent RAG increments.

---

# Day 19: Grounded RAG Assistant

## Objective

Use RetailMind's semantic knowledge base to produce retrieval-grounded LLM answers.

RAG stands for:

**Retrieval-Augmented Generation**

## Pipeline

```text
Customer / Staff Question
          ↓
Question Embedding
          ↓
Day 18 FAISS Store
          ↓
Top Relevant Passages
          ↓
Grounded Prompt
          ↓
LLM
          ↓
Answer + Supporting Sources
```

## Grounding Rules

The assistant is instructed to:

1. Answer from retrieved RetailMind context.
2. Avoid inventing unsupported product or policy information.
3. State when the available knowledge does not contain the answer.
4. Cite supporting retrieved passages.
5. Keep responses concise and useful.

## Hallucination Testing

Questions outside the RetailMind knowledge base are used to test whether the assistant refuses to fabricate an answer.

Example:

```text
Who won the football World Cup?
```

If this information is not available in RetailMind's vector store, the assistant should state that the available knowledge base does not contain the answer.

## Source Verification

The RAG assistant returns:

- Generated answer
- Supporting passages
- Source metadata

This allows retrieved evidence to be inspected alongside the generated answer.

## Main Source File

```text
src/day19_rag_assistant.py
```

## Reused Artifact

Day 19 directly reuses:

```text
models/day18_faiss/
```

No new vector store is created.

---
---

# Day 20: RAG Evaluation

## Objective

Evaluate the Day 19 Retrieval-Augmented Generation assistant for answer quality, grounding, source support, and hallucination handling.

## Evaluation Approach

The evaluation uses a small collection of:

- Product-information questions
- Store-policy questions
- Questions with unavailable information

## Workflow

```text
Evaluation Question
        ↓
Day 19 RAG Assistant
        ↓
Retrieved Passages
        ↓
Generated Answer
        ↓
Faithfulness Review
        ↓
Evaluation Report
```

## Evaluation Criteria

- **Faithfulness:** Whether the answer is supported by retrieved passages.
- **Source Relevance:** Whether the retrieved passages are relevant to the question.
- **Abstention:** Whether the assistant appropriately declines unsupported questions.
- **Grounding:** Whether factual claims are traceable to the knowledge base.

## Main Notebook

```text
notebooks/day20_rag_evaluation.ipynb
```

## Generated Report

```text
reports/day20_rag_evaluation.csv
```

Manual quality scores are recorded only after reviewing actual answers and supporting passages.

---

# Day 21: Tool-Calling Retail Assistant

## Objective

Extend RetailMind AI with an assistant that can execute tools for historical order and product-information lookups.

## Dataset

UCI Online Retail II historical transaction data.

## Available Tools

- Order/invoice lookup
- Historical product-sales lookup
- RetailMind RAG knowledge search

## Architecture

```text
Customer Question
        ↓
Gemini Tool Selection
        ↓
Selected Python Tool
        ↓
Tool Execution
        ↓
Tool Result
        ↓
Final Answer
```

## Function Calling

The LLM identifies which tool is needed and supplies the required arguments from the user's question.

## Multi-Tool Requests

The assistant can execute more than one tool when a request involves multiple information needs.

## RAG Integration

Day 21 reuses the Day 19 RAG assistant for product and policy questions.

## Data Limitations

Online Retail II contains historical transactions rather than live operational data.

The assistant does not invent:

- Current shipping status
- Delivery tracking
- Current warehouse inventory

## Main Source File

```text
src/day21_tool_agent.py
```

## Notebook

```text
notebooks/day21_tool_agent.ipynb
```

---

# Day 22: Multi-Agent Orchestration

## Objective

Coordinate specialized support, order, and inventory agents into one end-to-end RetailMind workflow.

## Framework

LangGraph is used to model the workflow as a graph of specialized nodes connected through a supervisor.

## Specialized Agents

### Order Agent

Handles historical invoice and transaction lookups.

### Inventory Agent

Handles product-code and historical sales lookups.

### Support Agent

Uses the Day 19 RAG assistant for product and policy information.

## Supervisor

The supervisor:

1. Examines the customer request.
2. Identifies required specialist agents.
3. Routes execution to the appropriate agent.
4. Tracks completed tasks.
5. Routes remaining tasks.
6. Ends the workflow when all required tasks are complete.

The current prototype uses deterministic routing rules.

## Shared State

The agents share:

- Original customer question
- Required tasks
- Completed tasks
- Intermediate tool results
- Next agent
- Final answer

## Architecture

```text
Customer Question
        ↓
Supervisor
        ↓
 ┌───────────────┐
 │ Order Agent   │
 │ Inventory     │
 │ Support Agent │
 └───────────────┘
        ↓
Shared State
        ↓
Supervisor
        ↓
Next Agent or Finish
        ↓
Combined Response
```

## Multi-Step Requests

The workflow supports questions involving several agents.

Example:

```text
Check invoice 489434, stock 85048,
and explain the return policy.
```

The supervisor can route this request through:

1. Order agent
2. Inventory agent
3. Support agent

The intermediate results are preserved and combined into the final response.

## Error Handling

The workflow handles:

- Missing invoice numbers
- Unknown product codes
- Unavailable knowledge-base information
- Incomplete customer requests

The assistant reports unavailable information rather than inventing results.

## Reused Components

Day 22 reuses:

```text
src/day21_tool_agent.py
src/day19_rag_assistant.py
models/day18_faiss/
```

## Main Source File

```text
src/day22_multi_agent.py
```

## Notebook

```text
notebooks/day22_multi_agent.ipynb
```

## Running Day 22

```bash
python src/day22_multi_agent.py
```

## Milestone

Day 22 integrates semantic retrieval, RAG, function calling, and multi-agent orchestration into a unified RetailMind support workflow.

The resulting prototype can retrieve product and policy information and perform read-only historical order and inventory lookups through specialized agents.
