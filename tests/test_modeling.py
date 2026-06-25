import pytest
import pandas as pd
import numpy as np
import torch   # ← اضافه شد
from src.core.modeling import perform_kmeans, train_classifier, SimpleNN, train_nn_regression

class TestModeling:
    def test_kmeans_returns_correct_shape(self, sample_quality_data):
        features = ['weight', 'purity', 'density', 'surface_defects']
        result = perform_kmeans(sample_quality_data, features, n_clusters=3)
        assert result['labels'].shape[0] == len(sample_quality_data)
        assert result['silhouette'] >= -1 and result['silhouette'] <= 1
        assert len(result['model'].cluster_centers_) == 3

    def test_random_forest_classifier(self):
        np.random.seed(42)
        n = 100
        df = pd.DataFrame({
            'weight': np.random.uniform(0.1, 1.0, n),
            'purity': np.random.uniform(0.95, 1.0, n),
            'density': np.random.uniform(19, 22, n),
            'surface_defects': np.random.poisson(2, n),
            'quality_label': np.random.choice([0, 1], n)
        })
        result = train_classifier(df, ['weight', 'purity', 'density', 'surface_defects'], target_col='quality_label')
        assert 0.0 <= result['accuracy'] <= 1.0
        assert result['accuracy'] > 0.4

    def test_neural_network_regression(self, sample_quality_data):
        features = ['weight', 'purity', 'density']
        model = train_nn_regression(sample_quality_data, features, target_col='surface_defects', epochs=5)
        assert isinstance(model, SimpleNN)
        test_input = torch.tensor([[0.5, 0.99, 19.5]], dtype=torch.float32)
        with torch.no_grad():
            output = model(test_input)
        assert output.shape == (1, 1)