import pytest
from src.core.data_processing import load_metal_data, metals_to_dataframe, clean_data
from src.core.statistics import control_chart_simulation
from src.core.modeling import perform_kmeans
import pandas as pd
import tempfile

def test_full_workflow():
    # 1. ساخت فایل CSV موقت با داده‌های واقعی
    data = {
        'metal_type': ['Gold']*5 + ['Platinum']*5,
        'weight': [0.5,0.6,0.55,0.52,0.58, 0.7,0.72,0.68,0.71,0.69],
        'purity': [0.999,0.998,0.999,0.997,0.999, 0.995,0.996,0.995,0.996,0.995],
        'density': [19.3]*5 + [21.4]*5,
        'length': [10,11,10,12,10, 9,10,9,10,9],
        'width': [5,5,5,5,5, 4,4,4,4,4],
        'thickness': [0.5]*10,
        'surface_defects': [2,1,0,3,2, 1,0,2,1,0]
    }
    df = pd.DataFrame(data)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df.to_csv(f.name, index=False)
        temp_path = f.name

    # 2. بارگذاری داده
    metals = load_metal_data(temp_path)
    assert len(metals) == 10

    # 3. تبدیل به DataFrame و پاکسازی
    df_loaded = metals_to_dataframe(metals)
    df_clean = clean_data(df_loaded)
    assert len(df_clean) == 10

    # 4. محاسبه نمودار کنترل
    chart_res = control_chart_simulation(df_clean, feature='weight')
    assert 'ucl' in chart_res

    # 5. اجرای K-Means
    kmeans_res = perform_kmeans(df_clean, ['weight', 'purity', 'density', 'surface_defects'], n_clusters=2)
    assert kmeans_res['silhouette'] > -1