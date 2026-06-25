import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from src.utils.helpers import setup_logger

logger = setup_logger("Statistics")

def calculate_process_capability(data, lsl, usl):
    """محاسبه Cp, Cpk"""
    logger.debug(f"Calculating capability for {len(data)} samples, LSL={lsl}, USL={usl}")
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    cp = (usl - lsl) / (6 * std) if std != 0 else np.inf
    cpu = (usl - mean) / (3 * std) if std != 0 else np.inf
    cpl = (mean - lsl) / (3 * std) if std != 0 else np.inf
    cpk = min(cpu, cpl)
    logger.info(f"Capability: Cp={cp:.3f}, Cpk={cpk:.3f}, mean={mean:.3f}, std={std:.3f}")
    return {"Cp": cp, "Cpk": cpk, "mean": mean, "std": std}

def xbar_chart(data, subgroup_size=5):
    """نمودار کنترل X-bar (میانگین زیرگروه‌ها)"""
    if isinstance(data, np.ndarray) and data.ndim == 1:
        n_subgroups = len(data) // subgroup_size
        data = data[:n_subgroups*subgroup_size].reshape(n_subgroups, subgroup_size)
        logger.debug(f"Reshaped data into {n_subgroups} subgroups of size {subgroup_size}")
    subgroup_means = np.mean(data, axis=1)
    grand_mean = np.mean(subgroup_means)
    r_bar = np.mean(np.max(data, axis=1) - np.min(data, axis=1))
    A2 = 0.577  # for subgroup size 5
    ucl = grand_mean + A2 * r_bar
    lcl = grand_mean - A2 * r_bar
    logger.info(f"X-bar chart: grand mean={grand_mean:.3f}, UCL={ucl:.3f}, LCL={lcl:.3f}")
    return {"grand_mean": grand_mean, "ucl": ucl, "lcl": lcl, "subgroup_means": subgroup_means}

def control_chart_simulation(df, feature='weight'):
    """نمونه ساده: رسم حدود کنترل برای یک ویژگی"""
    values = df[feature].values
    mean = np.mean(values)
    std = np.std(values)
    ucl = mean + 3*std
    lcl = mean - 3*std
    out_of_control = np.where((values > ucl) | (values < lcl))[0]
    logger.info(f"Control limits for {feature}: LCL={lcl:.3f}, UCL={ucl:.3f}, "
                f"out-of-control points: {len(out_of_control)}")
    return {"lcl": lcl, "ucl": ucl, "mean": mean, "out_of_control_indices": out_of_control}