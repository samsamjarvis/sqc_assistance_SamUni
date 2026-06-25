import pandas as pd
import numpy as np
from src.utils.helpers import setup_logger
from src.core.metal_classes import Gold, Platinum, Palladium

logger = setup_logger("DataProcessing")

def load_metal_data(filepath):
    """خواندن داده از CSV و تبدیل به اشیاء فلزات"""
    logger.info(f"Loading data from {filepath}")
    try:
        df = pd.read_csv(filepath)
        logger.debug(f"Raw data shape: {df.shape}")
    except Exception as e:
        logger.error(f"Failed to read CSV: {e}", exc_info=True)
        raise

    metals = []
    for idx, row in df.iterrows():
        metal_type = row['metal_type']
        try:
            if metal_type == 'Gold':
                metal = Gold(row['weight'], row['purity'], row['density'],
                             row['length'], row['width'], row['thickness'],
                             row['surface_defects'])
            elif metal_type == 'Platinum':
                metal = Platinum(row['weight'], row['purity'], row['density'],
                                 row['length'], row['width'], row['thickness'],
                                 row['surface_defects'])
            elif metal_type == 'Palladium':
                metal = Palladium(row['weight'], row['purity'], row['density'],
                                  row['length'], row['width'], row['thickness'],
                                  row['surface_defects'])
            else:
                logger.warning(f"Unknown metal type at row {idx}: {metal_type}")
                continue
            metals.append(metal)
        except Exception as e:
            logger.error(f"Error creating metal at row {idx}: {e}", exc_info=True)
            continue

    logger.info(f"Loaded {len(metals)} metal records")
    return metals

def metals_to_dataframe(metals):
    """تبدیل لیست فلزات به DataFrame"""
    data = []
    for m in metals:
        data.append({
            'type': m.get_metal_type(),
            'weight': m.weight,
            'purity': m.purity,
            'density': m.density,
            'length': m.length,
            'width': m.width,
            'thickness': m.thickness,
            'surface_defects': m.surface_defects
        })
    df = pd.DataFrame(data)
    logger.debug(f"DataFrame created with {len(df)} rows")
    return df

def clean_data(df):
    """پاکسازی اولیه: حذف نال، outlier ساده"""
    original_len = len(df)
    df = df.dropna()
    after_dropna = len(df)
    if original_len != after_dropna:
        logger.warning(f"Removed {original_len - after_dropna} rows with NaN")

    for col in ['weight', 'purity', 'density', 'length', 'width', 'thickness', 'surface_defects']:
        if col in df.columns:
            before = len(df)
            df = df[df[col] >= 0]
            if len(df) != before:
                logger.warning(f"Removed {before - len(df)} rows with negative {col}")

    if 'purity' in df.columns:
        before = len(df)
        df = df[df['purity'] <= 1]
        if len(df) != before:
            logger.warning(f"Removed {before - len(df)} rows with purity > 1")

    logger.info(f"Data cleaned, final shape: {df.shape}")
    return df