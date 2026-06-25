import numpy as np
import pandas as pd
import os
import random

# تنظیم seed برای تکرارپذیری
np.random.seed(42)
random.seed(42)

# تعریف محدوده پارامترها برای هر فلز
METAL_SPECS = {
    "Gold": {
        "weight": (0.1, 1.0),        # کیلوگرم
        "purity": (0.950, 0.9999),    # خلوص
        "density": (19.2, 19.4),      # چگالی g/cm³
        "length": (5.0, 50.0),        # میلی‌متر
        "width": (5.0, 50.0),
        "thickness": (0.5, 5.0),
        "defect_rate": 0.05,          # نرخ پایه عیوب
        "outlier_prob": 0.02          # احتمال داده پرت
    },
    "Platinum": {
        "weight": (0.2, 1.2),
        "purity": (0.980, 0.9999),
        "density": (21.4, 21.5),
        "length": (5.0, 50.0),
        "width": (5.0, 50.0),
        "thickness": (0.5, 5.0),
        "defect_rate": 0.03,
        "outlier_prob": 0.02
    },
    "Palladium": {
        "weight": (0.15, 0.8),
        "purity": (0.990, 0.9999),
        "density": (11.9, 12.1),
        "length": (5.0, 50.0),
        "width": (5.0, 50.0),
        "thickness": (0.5, 5.0),
        "defect_rate": 0.07,
        "outlier_prob": 0.02
    }
}

def add_noise(value, noise_level=0.02):
    """افزودن نویز گاوسی به مقدار (نسبی)"""
    noise = np.random.normal(1.0, noise_level)
    return value * noise

def generate_metal_dataset(n_samples=10000, outlier_extra=True):
    """
    تولید دیتاست شامل سه نوع فلز با نویز و داده‌های پرت
    outlier_extra: اگر True باشد outliers شدیدتر هم اضافه می‌کند
    """
    # توزیع فلزات: طلا 50%، پلاتین 30%، پالادیوم 20%
    metal_types = np.random.choice(
        list(METAL_SPECS.keys()),
        size=n_samples,
        p=[0.5, 0.3, 0.2]
    )
    
    data = []
    for metal in metal_types:
        specs = METAL_SPECS[metal]
        
        # تولید مقادیر پایه
        weight = np.random.uniform(*specs["weight"])
        purity = np.random.uniform(*specs["purity"])
        density = np.random.uniform(*specs["density"])
        length = np.random.uniform(*specs["length"])
        width = np.random.uniform(*specs["width"])
        thickness = np.random.uniform(*specs["thickness"])
        
        # اعمال نویز معمولی (2% تغییر)
        weight = add_noise(weight, 0.02)
        purity = add_noise(purity, 0.005)   # خلوص نویز کمتری داشته باشد
        density = add_noise(density, 0.01)
        length = add_noise(length, 0.03)
        width = add_noise(width, 0.03)
        thickness = add_noise(thickness, 0.05)
        
        # تعداد عیوب سطحی با توزیع پواسون
        surface_defects = np.random.poisson(specs["defect_rate"] * 10)
        
        # --- افزودن داده‌های پرت (Outlier) ---
        # احتمال ایجاد outlier در هر رکورد
        if np.random.random() < specs["outlier_prob"]:
            # انتخاب یک ویژگی تصادفی برای outlier کردن
            outlier_type = np.random.choice(["weight", "purity", "density", "defects"])
            if outlier_type == "weight":
                weight *= np.random.uniform(1.5, 3.0)   # وزن خیلی زیاد
            elif outlier_type == "purity":
                purity *= np.random.uniform(0.7, 0.9)    # خلوص کم غیرعادی
            elif outlier_type == "density":
                density *= np.random.uniform(0.5, 1.5)   # چگالی عجیب
            elif outlier_type == "defects":
                surface_defects += np.random.randint(5, 15)  # عیوب خیلی زیاد
        
        # outlier شدید (اختیاری) برای تست کنترل کیفیت
        if outlier_extra and np.random.random() < 0.01:
            weight *= np.random.uniform(2.0, 5.0)
            surface_defects += 20
        
        # محدود کردن مقادیر به بازه منطقی
        purity = min(max(purity, 0.90), 1.0)
        weight = max(weight, 0.05)
        density = max(density, 5.0)
        
        data.append([
            metal, weight, purity, density, length, width, thickness, surface_defects
        ])
    
    columns = ["metal_type", "weight", "purity", "density", "length", "width", "thickness", "surface_defects"]
    df = pd.DataFrame(data, columns=columns)
    return df

if __name__ == "__main__":
    # تولید 15000 رکورد
    df = generate_metal_dataset(n_samples=15000, outlier_extra=True)
    
    # اطمینان از وجود پوشه data/raw
    os.makedirs("data/raw", exist_ok=True)
    filepath = "data/raw/metals_data.csv"
    df.to_csv(filepath, index=False)
    
    print(f"✅ دیتاست با {len(df)} رکورد در {filepath} ذخیره شد.")
    print("\n📊 نمونه داده:")
    print(df.head(10))
    print("\n📈 آمار ساده:")
    print(df.describe())
    
    # نمایش تعداد outliers در وزن (مقادیر بالای 2 کیلوگرم)
    heavy = df[df['weight'] > 2.0]
    print(f"\n🚨 تعداد رکوردهای با وزن غیرعادی (>2.0 kg): {len(heavy)}")