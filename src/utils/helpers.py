import logging
import sys
import os
from logging.handlers import RotatingFileHandler

def setup_logger(name="SQC_Assistant", log_file="logs/project.log", level=logging.DEBUG):
    """تنظیم logger با ذخیره در فایل (چرخشی) و نمایش در کنسول"""
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # جلوگیری از اضافه شدن چندباره handler
    if logger.handlers:
        logger.handlers.clear()

    # فرمت لاگ: زمان - نام - سطح - فایل:خط - پیام
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # هندلر فایل با چرخش (حداکثر 10 مگابایت، 5 فایل پشتیبان)
    file_handler = RotatingFileHandler(log_file, maxBytes=10*1024*1024, backupCount=5, encoding='utf-8')
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # هندلر کنسول (برای نمایش در ترمینال)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger

def handle_error(func):
    """دکوراتور برای ثبت خودکار خطاها در لاگ"""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger = setup_logger()
            logger.exception(f"Error in {func.__name__}: {str(e)}")
            raise
    return wrapper

# لاگر پیشفرض برای استفاده سریع در ماژول‌ها
default_logger = setup_logger()