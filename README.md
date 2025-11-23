# AI-Powered-Product-Purchase-Likelihood🛒 AI-Powered Product Purchase Likelihood Predictor

A Streamlit-based Machine Learning Dashboard

This project predicts whether a customer is likely to purchase a product based on their behavior and demographic data. It combines machine learning, data preprocessing, model evaluation, and interactive visualization inside a compact Streamlit dashboard.

🚀 Features
✅ End-to-End Machine Learning Pipeline

Data preprocessing (imputation, encoding, scaling)

Stratified train-test split to maintain class balance

Hyperparameter tuning with GridSearchCV

Best model selection using cross-validated accuracy

🎯 Models Used

Logistic Regression

Decision Tree Classifier

📊 Dashboard Insights

Compact plots:

Model CV accuracy comparison

Confusion matrix

ROC curves

Detailed test-set evaluation (Accuracy, AUC, classification report)

Real-time user prediction (with gauge visualization)

Feature importance chart

Quick business insights section

🧠 Prediction Module

Users can input:

Time on site

Age

Gender

Ads clicked

Previous purchases

The system outputs:

Purchase probability

Final prediction

Recommendation insights

🛠️ Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit

📂 Project Workflow

Load Dataset (product_purchase_.xlsx)

Data Cleaning & Encoding

Median imputation

Label encoding (Gender)

Target binarization (Purchase)

Model Training

Logistic Regression Pipeline (Scaling + LR)

Decision Tree Pipeline

Hyperparameter Tuning

GridSearchCV with 5-fold stratified CV

Model Evaluation

Accuracy

ROC-AUC

Confusion matrix

Dashboard Rendering

Charts converted to Base64 for compact display

Interactive prediction visualizations

📈 Output Screens (Includes)

CV accuracy comparison (bar chart)

Confusion matrix heatmap

ROC curve

Gauge-meter purchase probability

Feature importance bar chart

▶️ How to Run
pip install streamlit pandas numpy scikit-learn matplotlib seaborn plotly
streamlit run app.py


Make sure product_purchase_.xlsx is in the same directory.

📌 Understanding Business Impact

This tool helps businesses:

Identify potential buyers

Target high-intent customers

Improve ad placement strategies

Boost conversion rates

🙌 Author
Prakhar Mehrotra
