import pytest
import pandas as pd
import numpy as np
from src.core.metal_classes import Gold, Platinum, Palladium

@pytest.fixture
def sample_metal_list():
    """لیست نمونه از ۱۰ فلز تصادفی برای تست"""
    metals = []
    for _ in range(10):
        metal_type = np.random.choice(['Gold', 'Platinum', 'Palladium'])
        if metal_type == 'Gold':
            metals.append(Gold(0.5, 0.999, 19.3, 10, 5, 0.5, 2))
        elif metal_type == 'Platinum':
            metals.append(Platinum(0.7, 0.995, 21.4, 9, 4, 0.6, 3))
        else:
            metals.append(Palladium(0.4, 0.999, 12.0, 8, 3, 0.4, 4))
    return metals

@pytest.fixture
def sample_dataframe(sample_metal_list):
    """دیتافریم ساخته شده از لیست فلزات"""
    from src.core.data_processing import metals_to_dataframe
    return metals_to_dataframe(sample_metal_list)

@pytest.fixture
def clean_dataframe(sample_dataframe):
    """دیتافریم پس از پاکسازی"""
    from src.core.data_processing import clean_data
    return clean_data(sample_dataframe)

@pytest.fixture
def sample_quality_data():
    """داده‌های مصنوعی برای تست کیفیت (وزن با میانگین ۱۰ و انحراف ۲)"""
    np.random.seed(42)
    return pd.DataFrame({
        'weight': np.random.normal(10, 2, 100),
        'purity': np.random.uniform(0.95, 1.0, 100),
        'density': np.random.uniform(19, 22, 100),
        'surface_defects': np.random.poisson(2, 100)
    })