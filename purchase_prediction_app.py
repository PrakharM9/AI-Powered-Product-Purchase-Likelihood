import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io, base64
import plotly.graph_objects as go 

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve, classification_report

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def show_small_plot(fig, width=360):
    b64 = fig_to_base64(fig)
    html = f"<div style='display:flex;justify-content:center;margin:6px 0;'><img src='data:image/png;base64,{b64}' width='{width}'/></div>"
    st.markdown(html, unsafe_allow_html=True)

st.set_page_config(page_title="AI-Powered Product Purchase Predictor", layout="wide")
st.title("AI-Powered Product Purchase Likelihood Predictor (Compact Dashboard)")

file_path = "product_purchase_.xlsx"
df = pd.read_excel(file_path)

le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'].astype(str))
df['Purchase'] = df['Purchase'].apply(lambda x: 1 if x >= 1 else 0)

imputer = SimpleImputer(strategy="median")
df[df.columns] = imputer.fit_transform(df)

X = df[['TimeOnSite', 'Age', 'Gender', 'AdsClicked', 'PreviousPurchases']]
y = df['Purchase']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

log_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(max_iter=2000, class_weight='balanced'))
])
log_params = {
    'clf__C': [0.01, 0.1, 1, 10],
    'clf__penalty': ['l2'],
    'clf__solver': ['lbfgs', 'liblinear']
}

tree_pipeline = Pipeline([
    ('clf', DecisionTreeClassifier(random_state=42, class_weight='balanced'))
])
tree_params = {
    'clf__max_depth': [2, 4, 6, None],
    'clf__min_samples_split': [2, 5, 10],
    'clf__min_samples_leaf': [1, 2, 4]
}

log_grid = GridSearchCV(log_pipeline, log_params, cv=cv, scoring='accuracy', n_jobs=-1)
log_grid.fit(X_train, y_train)
tree_grid = GridSearchCV(tree_pipeline, tree_params, cv=cv, scoring='accuracy', n_jobs=-1)
tree_grid.fit(X_train, y_train)

log_cv_acc = log_grid.best_score_
tree_cv_acc = tree_grid.best_score_

final_log = log_grid.best_estimator_
final_tree = tree_grid.best_estimator_

final_log.fit(X_train, y_train)
final_tree.fit(X_train, y_train)

y_pred_log = final_log.predict(X_test)
y_prob_log = final_log.predict_proba(X_test)[:, 1]
log_test_acc = accuracy_score(y_test, y_pred_log)
log_auc = roc_auc_score(y_test, y_prob_log)

y_pred_tree = final_tree.predict(X_test)
y_prob_tree = final_tree.predict_proba(X_test)[:, 1]
tree_test_acc = accuracy_score(y_test, y_pred_tree)
tree_auc = roc_auc_score(y_test, y_prob_tree)

best_model = final_log if log_cv_acc >= tree_cv_acc else final_tree
best_model_name = type(best_model.named_steps['clf']).__name__

col_a, col_b, col_c = st.columns([1,1,1])
with col_a:
    st.metric("Best Model (by CV)", best_model_name)
with col_b:
    st.metric("Logistic CV Acc", f"{log_cv_acc:.2f}")
with col_c:
    st.metric("Tree CV Acc", f"{tree_cv_acc:.2f}")

st.markdown("---")

fig_accuracy, ax = plt.subplots(figsize=(3.2, 2.2))
models = ['Logistic', 'Decision Tree']
accuracies = [log_cv_acc, tree_cv_acc]
bars = ax.bar(models, accuracies, color=['#4D96FF', '#FF914D'])
ax.set_ylim(0, 1)
ax.set_ylabel("CV Accuracy")
ax.set_title("Model CV Accuracy")
for i, acc in enumerate(accuracies):
    ax.text(i, acc + 0.02, f"{acc:.2f}", ha='center', fontsize=9)
plt.tight_layout()

y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
fig_confusion, ax2 = plt.subplots(figsize=(3.2, 2.2))
sns.heatmap(cm, annot=True, fmt='d', cbar=False, ax=ax2, cmap='Greens')
ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")
ax2.set_title(f"Confusion Matrix ({best_model_name})")
plt.tight_layout()

fig_roc, ax3 = plt.subplots(figsize=(3.2, 2.2))
if y_prob_log is not None:
    fpr_l, tpr_l, _ = roc_curve(y_test, y_prob_log)
    ax3.plot(fpr_l, tpr_l, label=f'Logistic (AUC={log_auc:.2f})')
if y_prob_tree is not None:
    fpr_t, tpr_t, _ = roc_curve(y_test, y_prob_tree)
    ax3.plot(fpr_t, tpr_t, label=f'Tree (AUC={tree_auc:.2f})')
ax3.plot([0, 1], [0, 1], 'k--', linewidth=0.6)
ax3.set_xlabel('FPR')
ax3.set_ylabel('TPR')
ax3.set_title('ROC Curve')
ax3.legend(fontsize=8)
plt.tight_layout()

st.subheader("Compact Dashboard (side-by-side)")
col1, col2, col3 = st.columns(3)
with col1:
    show_small_plot(fig_accuracy, width=330)
with col2:
    show_small_plot(fig_confusion, width=330)
with col3:
    show_small_plot(fig_roc, width=330)

st.markdown("---")
st.subheader("Test Set Evaluation (Detailed)")

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Logistic Regression (test)**")
    st.write(f"Accuracy: {log_test_acc:.2f}")
    st.write(f"AUC: {log_auc:.2f}")
    st.text(classification_report(y_test, y_pred_log, zero_division=0))
with col2:
    st.markdown("**Decision Tree (test)**")
    st.write(f"Accuracy: {tree_test_acc:.2f}")
    st.write(f"AUC: {tree_auc:.2f}")
    st.text(classification_report(y_test, y_pred_tree, zero_division=0))

st.markdown("---")
st.subheader("Predict for new customer")
time_on_site = st.number_input("Time Spent on Website (minutes)", min_value=0.0, value=5.0)
age = st.number_input("Age", min_value=0, value=30)
gender = st.selectbox("Gender", ["Female", "Male"])
ads_clicked = st.number_input("Number of Ads Clicked", min_value=0, value=1)
prev_purchases = st.number_input("Previous Purchases", min_value=0, value=0)

if st.button("Predict Now"):
    gender_encoded = 1 if gender == "Male" else 0
    user_data = pd.DataFrame([[time_on_site, age, gender_encoded, ads_clicked, prev_purchases]], columns=X.columns)
    pred_prob = best_model.predict_proba(user_data)[0][1]
    threshold = 0.4
    pred = 1 if pred_prob >= threshold else 0

    st.write(f"**Predicted purchase probability:** {pred_prob*100:.2f}%")
    st.write("Likely to purchase" if pred == 1 else "❌ Unlikely to purchase")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pred_prob * 100,
        title={'text': "Purchase Likelihood (%)"},
        gauge={'axis': {'range': [0, 100]},
               'bar': {'color': "green" if pred_prob >= threshold else "red"}}
    ))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Influence")
    clf = best_model.named_steps['clf']
    if hasattr(clf, 'feature_importances_'):
        importances = clf.feature_importances_
    else:
        importances = abs(clf.coef_[0])
    feature_importance = pd.Series(importances, index=X.columns).sort_values(ascending=True)
    st.bar_chart(feature_importance)

    if pred == 1:
        st.info("Tip: Target similar customers with personalized offers.")
    else:
        st.info("Tip: Re-engage this customer with better ad placement or discount.")

st.markdown("---")
st.subheader("Business insights (quick)")
st.markdown("""
- Models trained using stratified split and GridSearchCV (to avoid leakage).  
- CV accuracy helps choose the best performer; confusion matrix shows misclassifications.  
- ROC curve visualizes model discrimination power (AUC closer to 1 = better).  
- The gauge and feature-impact visualization make this dashboard viva-ready 🎓.
""")
