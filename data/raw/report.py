import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import os
import arabic_reshaper
from bidi.algorithm import get_display
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------- تنظیم فونت matplotlib برای نمودارها ----------
plt.rcParams['font.family'] = 'DejaVu Sans'
import matplotlib.font_manager as fm
font_paths = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf',
    '/System/Library/Fonts/Helvetica.ttc',
    'C:/Windows/Fonts/arial.ttf'
]
for path in font_paths:
    if os.path.exists(path):
        fm.fontManager.addfont(path)
        plt.rcParams['font.family'] = fm.FontProperties(fname=path).get_name()
        break

# -------------------- توابع کمکی --------------------
def fix_farsi(text):
    if not isinstance(text, str):
        text = str(text)
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)

# -------------------- اطلاعات دانشجو --------------------
STUDENT_NAME = "مهدی سام‌زاده کرمانی"
UNIVERSITY = "دانشگاه آزاد اسلامی واحد شیراز"
MAJOR = "مهندسی صنایع"
COURSE = "تجزیه و تحلیل سیستم‌ها"
SECTION = "سکشن ۱۳:۱۵"
DATE = "خرداد ۱۴۰۵"

# خواندن داده
df = pd.read_csv('metals_data.csv')

# -------------------- آمار و محاسبات سراسری --------------------
stats = df.describe().round(3).T
stats_selected = stats[['count', 'mean', 'std', 'min', '50%', 'max']]
stats_selected.columns = ['تعداد', 'میانگین', 'انحراف', 'کمینه', 'میانه', 'بیشینه']

stats_by_metal = df.groupby('metal_type').mean().round(3)

outliers_defect = df[df['surface_defects'] > 5]
Q1 = df['weight'].quantile(0.25)
Q3 = df['weight'].quantile(0.75)
IQR = Q3 - Q1
upper_weight = Q3 + 1.5 * IQR
outliers_weight = df[df['weight'] > upper_weight]

avg_purity = df['purity'].mean()
max_defect = df['surface_defects'].max()
corr_matrix = df[['weight','purity','density','length','width','thickness','surface_defects']].corr()
max_corr = corr_matrix.where(~np.eye(corr_matrix.shape[0], dtype=bool)).max().max()

avg_weight_gold = df[df['metal_type']=='Gold']['weight'].mean()
avg_weight_platinum = df[df['metal_type']=='Platinum']['weight'].mean()
avg_weight_palladium = df[df['metal_type']=='Palladium']['weight'].mean()
avg_density_gold = df[df['metal_type']=='Gold']['density'].mean()
avg_density_platinum = df[df['metal_type']=='Platinum']['density'].mean()
avg_density_palladium = df[df['metal_type']=='Palladium']['density'].mean()

mean_w = df['weight'].mean()
std_w = df['weight'].std()
upper = mean_w + 3 * std_w
lower = mean_w - 3 * std_w

# -------------------- رسم نمودارها --------------------
def create_plots(df):
    plots = {}
    # 1. Metal Distribution
    plt.figure(figsize=(10,6))
    counts = df['metal_type'].value_counts()
    plt.bar(counts.index, counts.values, color=['gold', 'silver', 'darkgray'])
    plt.title('Metal Distribution', fontsize=16)
    plt.xlabel('Metal Type', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.tight_layout()
    plt.savefig('plot1.png', dpi=150); plt.close()
    plots['plot1'] = 'plot1.png'

    # 2. Weight Distribution
    plt.figure(figsize=(10,6))
    df['weight'].hist(bins=30, color='skyblue', edgecolor='black')
    plt.title('Weight Distribution', fontsize=16)
    plt.xlabel('Weight', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    plt.savefig('plot2.png', dpi=150); plt.close()
    plots['plot2'] = 'plot2.png'

    # 3. Purity Distribution
    plt.figure(figsize=(10,6))
    df['purity'].hist(bins=20, color='lightgreen', edgecolor='black')
    plt.title('Purity Distribution', fontsize=16)
    plt.xlabel('Purity', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    plt.savefig('plot3.png', dpi=150); plt.close()
    plots['plot3'] = 'plot3.png'

    # 4. Surface Defects Boxplot
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df, x='surface_defects', color='lightcoral')
    plt.title('Surface Defects Boxplot', fontsize=16)
    plt.xlabel('Number of Surface Defects', fontsize=12)
    plt.tight_layout()
    plt.savefig('plot4.png', dpi=150); plt.close()
    plots['plot4'] = 'plot4.png'

    # 5. Density by Metal Type
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df, x='metal_type', y='density', hue='metal_type', palette='Set2', legend=False)
    plt.title('Density by Metal Type', fontsize=16)
    plt.xlabel('Metal Type', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.tight_layout()
    plt.savefig('plot5.png', dpi=150); plt.close()
    plots['plot5'] = 'plot5.png'

    # 6. Weight by Metal Type
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df, x='metal_type', y='weight', hue='metal_type', palette='Set1', legend=False)
    plt.title('Weight by Metal Type', fontsize=16)
    plt.xlabel('Metal Type', fontsize=12)
    plt.ylabel('Weight', fontsize=12)
    plt.tight_layout()
    plt.savefig('plot6.png', dpi=150); plt.close()
    plots['plot6'] = 'plot6.png'

    # 7. Correlation Matrix
    plt.figure(figsize=(11,8))
    corr = df[['weight','purity','density','length','width','thickness','surface_defects']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5, annot_kws={'size':10})
    plt.title('Correlation Matrix', fontsize=16)
    plt.tight_layout()
    plt.savefig('plot7.png', dpi=150); plt.close()
    plots['plot7'] = 'plot7.png'

    # 8. Weight vs Length Scatter
    plt.figure(figsize=(10,6))
    sns.scatterplot(data=df, x='length', y='weight', hue='metal_type', alpha=0.6)
    plt.title('Weight vs Length', fontsize=16)
    plt.xlabel('Length', fontsize=12)
    plt.ylabel('Weight', fontsize=12)
    plt.tight_layout()
    plt.savefig('plot8.png', dpi=150); plt.close()
    plots['plot8'] = 'plot8.png'

    # 9. Control Chart for Weight
    plt.figure(figsize=(10,6))
    data_weight = df['weight'].values
    plt.plot(data_weight, marker='o', linestyle='-', markersize=4, color='blue', alpha=0.6)
    plt.axhline(mean_w, color='green', linestyle='--', label=f'Mean = {mean_w:.3f}')
    plt.axhline(upper, color='red', linestyle='--', label=f'UCL = {upper:.3f}')
    plt.axhline(lower, color='red', linestyle='--', label=f'LCL = {lower:.3f}')
    plt.title('Individual Control Chart for Weight', fontsize=16)
    plt.xlabel('Sample Index', fontsize=12)
    plt.ylabel('Weight', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig('plot9.png', dpi=150); plt.close()
    plots['plot9'] = 'plot9.png'

    # 10. K-Means Clustering
    X = df[['weight', 'purity']].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)
    plt.figure(figsize=(10,6))
    sns.scatterplot(data=df, x='weight', y='purity', hue='cluster', palette='Set1', alpha=0.7)
    plt.title('K-Means Clustering (Weight vs Purity)', fontsize=16)
    plt.xlabel('Weight', fontsize=12)
    plt.ylabel('Purity', fontsize=12)
    plt.tight_layout()
    plt.savefig('plot10.png', dpi=150); plt.close()
    plots['plot10'] = 'plot10.png'

    return plots

plot_files = create_plots(df)

# -------------------- فونت فارسی برای PDF --------------------
def find_font():
    possible = [
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
        '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf',
        '/System/Library/Fonts/Helvetica.ttc',
        'C:/Windows/Fonts/arial.ttf'
    ]
    for p in possible:
        if os.path.exists(p):
            return p
    return None

font_path = find_font()
if font_path:
    try:
        pdfmetrics.registerFont(TTFont('PersianFont', font_path))
        font_name = 'PersianFont'
    except:
        font_name = 'Helvetica'
else:
    font_name = 'Helvetica'

# -------------------- تابع رسم جدول --------------------
def draw_table(c, data, x, y, col_widths=None, row_height=26, font_size=11, header_color=colors.lightgrey):
    if not data:
        return
    num_cols = len(data[0])
    if col_widths is None:
        max_lens = [0]*num_cols
        for row in data:
            for j, cell in enumerate(row):
                w = c.stringWidth(fix_farsi(str(cell)), font_name, font_size)
                if w > max_lens[j]:
                    max_lens[j] = w
        col_widths = [int(w + 16) for w in max_lens]
    else:
        if len(col_widths) < num_cols:
            col_widths = col_widths + [80]*(num_cols - len(col_widths))
        elif len(col_widths) > num_cols:
            col_widths = col_widths[:num_cols]

    total_width = sum(col_widths)
    num_rows = len(data)
    table_height = num_rows * row_height

    if y - table_height < 35:
        row_height = max(20, row_height - 4)
        table_height = num_rows * row_height

    c.rect(x, y - table_height, total_width, table_height)
    for i in range(num_rows+1):
        c.line(x, y - i*row_height, x+total_width, y - i*row_height)
    x_pos = x
    for w in col_widths:
        c.line(x_pos, y, x_pos, y - table_height)
        x_pos += w

    for i, row in enumerate(data):
        x_pos = x
        for j, cell in enumerate(row):
            if i == 0:
                c.setFillColor(header_color)
                c.rect(x_pos, y - i*row_height - row_height, col_widths[j], row_height, fill=1)
                c.setFillColor(colors.black)
            text = fix_farsi(str(cell))
            c.setFont(font_name, font_size)
            text_width = c.stringWidth(text, font_name, font_size)
            x_cell = x_pos + col_widths[j] - text_width - 6
            y_cell = y - i*row_height - row_height + (row_height - font_size)/2 + 2
            c.drawString(x_cell, y_cell, text)
            x_pos += col_widths[j]

# -------------------- ساخت PDF --------------------
def create_pdf(filename):
    c = canvas.Canvas(filename, pagesize=A4)
    width, height = A4
    page_count = 0

    def draw_farsi(text, x, y, size=12, align='right'):
        fixed = fix_farsi(text)
        c.setFont(font_name, size)
        tw = c.stringWidth(fixed, font_name, size)
        if align == 'center':
            x = (width - tw)/2
        elif align == 'right':
            x = width - x - tw
        c.drawString(x, y, fixed)

    def new_page():
        nonlocal page_count
        c.showPage()
        page_count += 1

    # ---------- صفحه ۱: جلد ----------
    y = height - 40
    draw_farsi('گزارش تحلیل داده‌های فلزات گرانبها', 0, y, 24, align='center')
    y -= 40
    draw_farsi(f'دانشجو: {STUDENT_NAME}', 0, y, 16, align='center')
    y -= 25
    draw_farsi(f'دانشگاه: {UNIVERSITY}', 0, y, 16, align='center')
    y -= 25
    draw_farsi(f'رشته: {MAJOR}', 0, y, 16, align='center')
    y -= 25
    draw_farsi(f'درس: {COURSE}', 0, y, 16, align='center')
    y -= 25
    draw_farsi(f'{SECTION}', 0, y, 16, align='center')
    y -= 25
    draw_farsi(f'تاریخ: {DATE}', 0, y, 16, align='center')
    y -= 45
    draw_farsi('تهیه شده با Python و کتابخانه‌های Pandas, Matplotlib, Seaborn, ReportLab', 0, y, 10, align='center')
    new_page()

    # ---------- صفحه ۲: فهرست ----------
    y = height - 30
    draw_farsi('فهرست مطالب', 0, y, 18, align='center')
    y -= 35
    contents = [
        '۱. مقدمه ...................................... ۳',
        '۲. مرزهای سیستم، ورودی‌ها و خروجی‌ها ........... ۴',
        '۳. ساختار داده ................................ ۵',
        '۴. آمار توصیفی و معرفی ویژگی‌ها ................ ۶',
        '۵. توزیع متغیرها .............................. ۸',
        '۶. تحلیل تفکیکی بر اساس نوع فلز ............... ۱۲',
        '۷. ماتریس همبستگی ............................. ۱۴',
        '۸. کنترل چارت‌ها .............................. ۱۶',
        '۹. خوشه‌بندی K-Means .......................... ۱۸',
        '۱۰. شناسایی رکوردهای پرت ...................... ۱۹',
        '۱۱. نتیجه‌گیری ............................... ۲۱',
        '۱۲. پیشنهادات ................................ ۲۲'
    ]
    for line in contents:
        draw_farsi(line, 30, y, 12, align='right')
        y -= 22
    new_page()

    # ---------- صفحه ۳: مقدمه ----------
    y = height - 30
    draw_farsi('۱. مقدمه', 20, y, 16, align='right')
    y -= 35
    intro = [
        'این گزارش بر اساس فایل metals_data.csv شامل ۱۰۰۰ رکورد از سه نوع فلز گرانبها',
        '(طلا، پلاتین، پالادیوم) تهیه شده است. داده‌ها شامل مشخصات فیزیکی و کیفی هر قطعه',
        'فلز هستند. اهداف اصلی تحلیل عبارت‌اند از:',
        '',
        '• شناسایی ساختار و توزیع متغیرها',
        '• محاسبه آماره‌های توصیفی',
        '• بررسی همبستگی بین ویژگی‌ها',
        '• مقایسه فلزات مختلف از نظر وزن، خلوص، چگالی، ابعاد و تعداد عیوب سطحی',
        '• کشف رکوردهای پرت (Outlier) و داده‌های غیرعادی',
        '• بررسی کنترل فرایند با استفاده از نمودارهای کنترل',
        '• خوشه‌بندی داده‌ها با الگوریتم K-Means'
    ]
    for line in intro:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 20
    new_page()

    # ---------- صفحه ۴: مرزهای سیستم ----------
    y = height - 30
    draw_farsi('۲. مرزهای سیستم، ورودی‌ها و خروجی‌ها', 20, y, 16, align='right')
    y -= 35
    system_text = [
        'مرزهای سیستم:',
        'سیستم مورد بررسی شامل فرآیند تولید و کنترل کیفیت قطعات فلزات گرانبها است.',
        'ورودی‌های سیستم:',
        '• مواد اولیه (فلزات خام با خلوص مشخص)',
        '• فرآیند تولید (شکل‌دهی، برش، پرداخت)',
        '• پارامترهای فرآیند (دما، فشار، زمان)',
        'خروجی‌های سیستم:',
        '• قطعات تولیدی با مشخصات فیزیکی (وزن، ابعاد، چگالی)',
        '• کیفیت سطح (تعداد عیوب)',
        '• خلوص نهایی قطعه',
        '',
        'داده‌های موجود در این فایل، خروجی‌های اندازه‌گیری‌شده از قطعات تولیدی هستند.',
        'تحلیل این داده‌ها به بهبود فرآیند و کنترل کیفیت کمک می‌کند.'
    ]
    for line in system_text:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۵: ساختار داده ----------
    y = height - 30
    draw_farsi('۳. ساختار داده', 20, y, 16, align='right')
    y -= 35
    draw_farsi('جدول زیر ساختار ستون‌های داده را نشان می‌دهد:', 25, y, 12, align='right')
    y -= 30
    table_struct = [
        ['ستون', 'نوع داده', 'توضیح'],
        ['metal_type', 'String', 'نوع فلز (Gold, Platinum, Palladium)'],
        ['weight', 'Float', 'وزن قطعه'],
        ['purity', 'Float', 'درصد خلوص (بین ۰ تا ۱)'],
        ['density', 'Float', 'چگالی (g/cm³)'],
        ['length', 'Float', 'طول قطعه'],
        ['width', 'Float', 'عرض قطعه'],
        ['thickness', 'Float', 'ضخامت قطعه'],
        ['surface_defects', 'Integer', 'تعداد عیوب سطحی (۰ تا ۲۴)']
    ]
    draw_table(c, table_struct, 20, y, col_widths=[75, 65, 210], row_height=26, font_size=11)
    new_page()

    # ---------- صفحه ۶: آمار توصیفی ----------
    y = height - 30
    draw_farsi('۴. آمار توصیفی و معرفی ویژگی‌ها', 0, y, 16, align='center')
    y -= 35
    draw_farsi('جدول زیر خلاصه آماره‌های اصلی را نشان می‌دهد:', 25, y, 12, align='right')
    y -= 28
    table_data = [['متغیر'] + list(stats_selected.columns)]
    for idx, row in stats_selected.iterrows():
        table_data.append([idx] + [f'{v:.3f}' for v in row])
    draw_table(c, table_data, 20, y, None, row_height=26, font_size=11)
    y -= 26 * (len(table_data) + 1) + 10

    feature_desc = [
        'معرفی ویژگی‌های داده:',
        '• وزن (Weight): جرم قطعه بر حسب گرم. مهم‌ترین عامل در تشخیص نوع فلز.',
        '• خلوص (Purity): درصد خلوص فلز (بین ۰ تا ۱). میانگین ۰.۹۷۵ نشان‌دهنده کیفیت بالا.',
        '• چگالی (Density): جرم حجمی (g/cm³) که برای هر فلز مقداری نسبتاً ثابت دارد.',
        '• ابعاد (Length, Width, Thickness): طول، عرض و ضخامت قطعه.',
        '• عیوب سطحی (Surface Defects): تعداد نقص‌های سطحی که اغلب صفر است.'
    ]
    for line in feature_desc:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۷: عملیات جبری ----------
    y = height - 30
    draw_farsi('عملیات جبری مورد استفاده:', 20, y, 16, align='right')
    y -= 35
    algebra_text = [
        '• میانگین (Mean): μ = (Σx)/n',
        '• انحراف معیار (Std): σ = √(Σ(x-μ)²/n)',
        '• واریانس: σ²',
        '• چارک‌ها (Q1, Q3): صدک‌های ۲۵ و ۷۵',
        '• دامنه بین‌چارکی (IQR): Q3 - Q1',
        '• بیشینه و کمینه: نقاط انتهایی داده',
        'همه محاسبات با Pandas و NumPy انجام شده است.'
    ]
    for line in algebra_text:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحات ۸ تا ۱۱: نمودارهای توزیع ----------
    # صفحه ۸
    draw_farsi('۵. توزیع متغیرها', 0, height-30, 16, align='center')
    draw_farsi('نمودار ۱: توزیع فلزات', 25, height-55, 12, align='right')
    c.drawImage('plot1.png', 30, height-380, width=500, height=320)
    y = height - 430
    desc1 = ['تعداد نمونه‌ها برای هر سه فلز تقریباً برابر است.',
             'این توازن برای مدل‌سازی و تحلیل‌های مقایسه‌ای مفید است.']
    for line in desc1:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # صفحه ۹
    draw_farsi('نمودار ۲: توزیع وزن', 25, height-30, 12, align='right')
    c.drawImage('plot2.png', 30, height-380, width=500, height=320)
    y = height - 430
    desc2 = ['وزن‌ها عمدتاً در بازه ۰.۲ تا ۱.۲ گرم قرار دارند.',
             'چندین رکورد با وزن‌های بسیار بالا (بیش از ۲ گرم) به عنوان پرت شناسایی می‌شوند.']
    for line in desc2:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # صفحه ۱۰
    draw_farsi('نمودار ۳: توزیع خلوص', 25, height-30, 12, align='right')
    c.drawImage('plot3.png', 30, height-380, width=500, height=320)
    y = height - 430
    desc3 = ['توزیع خلوص به شدت به سمت مقادیر بالا متمایل است.',
             'میانگین ۰.۹۷۵ و میانه ۰.۹۸۷ نشان‌دهنده کیفیت بالای قطعات است.']
    for line in desc3:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # صفحه ۱۱
    draw_farsi('نمودار ۴: جعبه‌ای عیوب سطحی', 25, height-30, 12, align='right')
    c.drawImage('plot4.png', 30, height-380, width=500, height=320)
    y = height - 430
    desc4 = ['اکثر قطعات عیوب سطحی صفر دارند (چارک اول و میانه صفر).',
             'چندین پرت با عیوب بالا (تا ۲۴) وجود دارد که نیاز به بررسی دارد.']
    for line in desc4:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۱۲: تحلیل تفکیکی ----------
    y = height - 30
    draw_farsi('۶. تحلیل تفکیکی بر اساس نوع فلز', 0, y, 16, align='center')
    y -= 35
    draw_farsi('میانگین متغیرها به تفکیک نوع فلز:', 25, y, 12, align='right')
    y -= 28
    table_data2 = [['فلز'] + list(stats_by_metal.columns)]
    for idx, row in stats_by_metal.iterrows():
        table_data2.append([idx] + [f'{v:.3f}' for v in row])
    draw_table(c, table_data2, 20, y, None, row_height=26, font_size=11)
    new_page()

    # ---------- صفحه ۱۳: توضیح جدول تفکیکی ----------
    y = height - 30
    draw_farsi('توضیح جدول تفکیکی:', 20, y, 16, align='right')
    y -= 35
    desc_metal = [
        f'• پلاتین سنگین‌ترین (میانگین {avg_weight_platinum:.3f} گرم)',
        f'• پالادیوم سبک‌ترین (میانگین {avg_weight_palladium:.3f} گرم)',
        f'• پالادیوم بالاترین خلوص (میانگین {df[df["metal_type"]=="Palladium"]["purity"].mean():.3f})',
        f'• چگالی پلاتین ({avg_density_platinum:.1f}) > طلا ({avg_density_gold:.1f}) > پالادیوم ({avg_density_palladium:.1f})',
        '• میانگین عیوب سطحی در پالادیوم بالاتر است.'
    ]
    for line in desc_metal:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۱۴: نمودار چگالی ----------
    draw_farsi('نمودار ۵: چگالی بر اساس نوع فلز', 25, height-30, 12, align='right')
    c.drawImage('plot5.png', 30, height-380, width=500, height=320)
    y = height - 430
    desc5 = ['چگالی هر فلز در محدوده‌ی مشخصی قرار دارد و تفاوت آشکاری بین سه فلز دیده می‌شود.',
             'پلاتین (۲۱.۴)، طلا (۱۹.۳) و پالادیوم (۱۲.۰) به‌خوبی قابل تشخیص هستند.']
    for line in desc5:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۱۵: نمودار وزن ----------
    draw_farsi('نمودار ۶: وزن بر اساس نوع فلز', 25, height-30, 12, align='right')
    c.drawImage('plot6.png', 30, height-380, width=500, height=320)
    y = height - 430
    desc6 = ['وزن پلاتین به‌طور میانگین بیشتر از طلا و پالادیوم است.',
             'پالادیوم کمترین وزن را دارد. پرت‌های وزنی در هر سه فلز دیده می‌شود.']
    for line in desc6:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۱۶: ماتریس همبستگی (اصلاح‌شده) ----------
    y = height - 30
    draw_farsi('۷. ماتریس همبستگی', 0, y, 16, align='center')
    y -= 35
    # عنوان فرعی با فاصله‌ی مناسب قبل از تصویر
    draw_farsi('ماتریس همبستگی پیرسون بین متغیرهای عددی:', 25, y, 13, align='right')
    y -= 30
    # تصویر با ابعاد کوچک‌تر
    c.drawImage('plot7.png', 40, height-425, width=520, height=365)
    y = height - 455
    corr_text = [
        'همبستگی پیرسون میزان رابطه خطی بین دو متغیر را اندازه‌گیری می‌کند.',
        f'حداکثر همبستگی در این داده‌ها حدود {max_corr:.2f} است که نشان‌دهنده استقلال نسبی متغیرهاست.',
        'این استقلال برای مدل‌سازی و تحلیل‌های بعدی مفید است.'
    ]
    for line in corr_text:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۱۷: کنترل چارت ----------
    y = height - 30
    draw_farsi('۸. کنترل چارت‌ها (Control Charts)', 0, y, 16, align='center')
    y -= 35
    c.drawImage('plot9.png', 30, height-380, width=500, height=320)
    y = height - 430
    control_text = [
        'نمودار کنترل فردی (Individual Chart) برای وزن قطعات:',
        f'CL = μ = {mean_w:.3f}',
        f'UCL = μ + 3σ = {upper:.3f}',
        f'LCL = μ - 3σ = {lower:.3f}',
        'نقاط خارج از حدود کنترل نشان‌دهنده وجود علل خاص و نیاز به بررسی است.',
        'در این داده‌ها، چندین نقطه خارج از محدوده مشاهده می‌شود.'
    ]
    for line in control_text:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۱۸: خوشه‌بندی K-Means ----------
    y = height - 30
    draw_farsi('۹. خوشه‌بندی با K-Means', 0, y, 16, align='center')
    y -= 35
    c.drawImage('plot10.png', 30, height-380, width=500, height=320)
    y = height - 430
    kmeans_text = [
        'الگوریتم K-Means با ۳ خوشه بر روی وزن و خلوص اعمال شده است.',
        'داده‌ها با StandardScaler نرمال‌سازی شده‌اند.',
        'خوشه‌ها بر اساس وزن و خلوص تفکیک شده‌اند و گروه‌های همگن را نشان می‌دهند.'
    ]
    for line in kmeans_text:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۱۹: شناسایی پرت‌ها ----------
    y = height - 30
    draw_farsi('۱۰. شناسایی رکوردهای پرت', 0, y, 16, align='center')
    y -= 35
    draw_farsi(f'• تعداد رکورد با عیوب سطحی > ۵: {len(outliers_defect)} رکورد ({len(outliers_defect)/len(df)*100:.1f}٪)', 25, y, 12, align='right')
    y -= 20
    draw_farsi(f'• بیشترین تعداد عیوب: {df["surface_defects"].max()}', 25, y, 12, align='right')
    y -= 20
    draw_farsi(f'• تعداد رکورد با وزن > {upper_weight:.2f}: {len(outliers_weight)} رکورد', 25, y, 12, align='right')
    y -= 30
    draw_farsi('نمودار ۷: پراکندگی وزن بر حسب طول', 25, y, 12, align='right')
    new_page()

    # ---------- صفحه ۲۰: نمودار پراکندگی ----------
    c.drawImage('plot8.png', 30, height-380, width=500, height=320)
    y = height - 430
    desc8 = ['رابطه وزن و طول رابطه‌ی خطی قوی ندارد و نقاط پراکنده هستند.',
             'فلزات مختلف با رنگ‌های متفاوت مشخص شده‌اند.',
             'چند نقطه با وزن بسیار بالا به عنوان پرت مشخص هستند.']
    for line in desc8:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۲۱: نتیجه‌گیری ----------
    y = height - 30
    draw_farsi('۱۱. نتیجه‌گیری', 0, y, 16, align='center')
    y -= 35
    conclusions = [
        f'۱. داده‌ها کامل هستند ({len(df)} رکورد، بدون مقدار گم‌شده).',
        f'۲. خلوص بسیار بالاست (میانگین {avg_purity*100:.1f}٪).',
        f'۳. چگالی مطابق استاندارد است (طلا {avg_density_gold:.1f}، پلاتین {avg_density_platinum:.1f}، پالادیوم {avg_density_palladium:.1f}).',
        f'۴. حداکثر همبستگی {max_corr:.2f} نشان‌دهنده استقلال ویژگی‌هاست.',
        f'۵. عیوب سطحی اغلب صفر و حداکثر {max_defect}.',
        f'۶. پلاتین سنگین‌ترین ({avg_weight_platinum:.3f} گرم) و پالادیوم کم‌چگال‌ترین.',
        f'۷. پالادیوم بالاترین خلوص (میانگین {df[df["metal_type"]=="Palladium"]["purity"].mean():.3f}) و بیشترین عیوب.',
        '۸. کنترل چارت نشان‌دهنده وجود نقاط خارج از کنترل است.',
        '۹. خوشه‌بندی K-Means گروه‌های متمایزی بر اساس وزن و خلوص نشان داد.'
    ]
    for line in conclusions:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18
    new_page()

    # ---------- صفحه ۲۲: پیشنهادات ----------
    y = height - 30
    draw_farsi('۱۲. پیشنهادات', 0, y, 16, align='center')
    y -= 35
    suggestions = [
        '• ساخت مدل طبقه‌بندی برای پیش‌بینی نوع فلز.',
        '• بررسی تأثیر ابعاد بر وزن با رگرسیون چندگانه.',
        '• خوشه‌بندی قطعات بر اساس ویژگی‌های فیزیکی.',
        '• حذف یا تبدیل رکوردهای پرت در صورت نیاز.',
        '• استفاده از داده‌های بیشتر برای بهبود دقت.',
        '• پیاده‌سازی سیستم کنترل کیفیت مبتنی بر نمودارهای کنترل.',
        '• تحلیل عمیق‌تر خوشه‌ها برای شناسایی عوامل مؤثر بر کیفیت.'
    ]
    for line in suggestions:
        draw_farsi(line, 25, y, 12, align='right')
        y -= 18

    c.save()

# -------------------- اجرا --------------------
create_pdf('report_optimized.pdf')
print("✅ گزارش نهایی با فونت بزرگ‌تر و چیدمان اصلاح‌شده ماتریس همبستگی تولید شد! فایل: report_optimized.pdf")