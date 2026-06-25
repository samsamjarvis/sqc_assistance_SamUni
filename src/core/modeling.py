import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score, accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from src.utils.helpers import setup_logger

logger = setup_logger("Modeling")

def perform_kmeans(df, features, n_clusters=3):
    """خوشه‌بندی K-Means روی ویژگی‌های انتخاب شده"""
    logger.info(f"Running K-Means with n_clusters={n_clusters}, features={features}")
    X = df[features].values
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    sil_score = silhouette_score(X, labels) if len(set(labels)) > 1 else -1
    logger.info(f"K-Means completed, silhouette score: {sil_score:.3f}")
    return {"model": kmeans, "labels": labels, "silhouette": sil_score}

def train_classifier(df, feature_cols, target_col='quality_label'):
    """دسته‌بندی (Random Forest) برای پیش‌بینی کیفیت"""
    X = df[feature_cols].values
    y = df[target_col].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info(f"Random Forest classifier accuracy: {acc:.3f}")
    return {"model": clf, "accuracy": acc}

class SimpleNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x)

def train_nn_regression(df, feature_cols, target_col='surface_defects', epochs=100, lr=0.001):
    logger.info(f"Training neural network on {len(df)} samples, epochs={epochs}")
    X = df[feature_cols].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32).reshape(-1, 1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = SimpleNN(X.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(torch.tensor(X_train))
        loss = criterion(pred, torch.tensor(y_train))
        loss.backward()
        optimizer.step()
        if epoch % 20 == 0:
            logger.debug(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        test_pred = model(torch.tensor(X_test))
        test_loss = criterion(test_pred, torch.tensor(y_test))
    logger.info(f"NN regression test loss: {test_loss.item():.4f}")
    return model