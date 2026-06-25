import pytest
import pandas as pd
import os
from src.core.data_processing import load_metal_data, metals_to_dataframe, clean_data

class TestDataProcessing:
    def test_metals_to_dataframe(self, sample_metal_list):
        df = metals_to_dataframe(sample_metal_list)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(sample_metal_list)
        assert list(df.columns) == ['type', 'weight', 'purity', 'density', 'length', 'width', 'thickness', 'surface_defects']

    def test_clean_data_removes_invalid_purity(self, sample_dataframe):
        # اضافه کردن یک رکورد با purity > 1
        bad_row = pd.DataFrame([{
            'type': 'Gold', 'weight': 0.5, 'purity': 1.2, 'density': 19.3,
            'length': 10, 'width': 5, 'thickness': 0.5, 'surface_defects': 1
        }])
        df_with_bad = pd.concat([sample_dataframe, bad_row], ignore_index=True)
        cleaned = clean_data(df_with_bad)
        assert len(cleaned) == len(sample_dataframe)  # bad row حذف شود

    def test_clean_data_removes_negative_weights(self, sample_dataframe):
        bad_row = pd.DataFrame([{
            'type': 'Gold', 'weight': -0.1, 'purity': 0.99, 'density': 19.3,
            'length': 10, 'width': 5, 'thickness': 0.5, 'surface_defects': 1
        }])
        df_with_bad = pd.concat([sample_dataframe, bad_row], ignore_index=True)
        cleaned = clean_data(df_with_bad)
        assert len(cleaned) == len(sample_dataframe)

    def test_load_metal_data_returns_correct_type(self, tmp_path):
        # ساخت فایل CSV موقت
        df = pd.DataFrame({
            'metal_type': ['Gold', 'Platinum'],
            'weight': [0.5, 0.7],
            'purity': [0.999, 0.995],
            'density': [19.3, 21.4],
            'length': [10, 9],
            'width': [5, 4],
            'thickness': [0.5, 0.6],
            'surface_defects': [2, 3]
        })
        filepath = tmp_path / "test_data.csv"
        df.to_csv(filepath, index=False)
        metals = load_metal_data(str(filepath))
        assert len(metals) == 2
        assert metals[0].get_metal_type() == "Gold"
        assert metals[1].get_metal_type() == "Platinum"