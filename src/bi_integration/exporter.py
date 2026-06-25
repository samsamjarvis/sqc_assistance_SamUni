import pandas as pd
import os
from src.config import DATA_OUTPUT_DIR
from src.utils.helpers import setup_logger

logger = setup_logger("Exporter")

def export_to_csv(df, filename="powerbi_data.csv"):
    os.makedirs(DATA_OUTPUT_DIR, exist_ok=True)
    filepath = os.path.join(DATA_OUTPUT_DIR, filename)
    df.to_csv(filepath, index=False)
    logger.info(f"Exported data to CSV: {filepath} (rows={len(df)})")
    return filepath

def export_to_excel(df, filename="powerbi_data.xlsx"):
    os.makedirs(DATA_OUTPUT_DIR, exist_ok=True)
    filepath = os.path.join(DATA_OUTPUT_DIR, filename)
    df.to_excel(filepath, index=False)
    logger.info(f"Exported data to Excel: {filepath} (rows={len(df)})")
    return filepath