import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, root_mean_squared_error, mean_absolute_error
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Linear: SVM, Logistic Regression
# Tree-based: Random Forest, XGBoost
# Neural Networks: Multilayer Perceptron (MLP)

def evaluate(y_true, y_pred, y_proba=None):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "rmse": root_mean_squared_error(y_true, y_pred)
    }

    if y_proba is not None:
        metrics["auc_ovr"] = roc_auc_score(
            y_true,
            y_proba,
            multi_class="ovr",
            average="macro"
        )
    else:
        metrics["auc_ovr"] = None

    return metrics

# using pipeline because SVM is not scale invariant 
def svm(X_train, y_train, X_test):
    model = Pipeline([
        ('scaler', StandardScaler()), 
        ('svm', SVC(kernel='linear', gamma='scale', class_weight='balanced', probability=True))])
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test) # for AUC evaluation

    return model, y_pred, y_prob

def log_reg(X_train, y_train, X_test):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    return model, y_pred, y_prob

def random_forest(X_train, y_train, X_test):
    model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    return model, y_pred, y_prob

def xgboost(X_train, y_train, X_test):
    model = XGBClassifier(n_estimators=100, eval_metric='mlogloss', random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    return model, y_pred, y_prob

def mlp(X_train, y_train, X_test):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64, 32), 
                              max_iter=500, 
                              activation='relu',
                              solver='adam',
                              early_stopping=True,
                              learning_rate_init=0.001,
                              validation_fraction=0.1,
                              random_state=42))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    return model, y_pred, y_prob


