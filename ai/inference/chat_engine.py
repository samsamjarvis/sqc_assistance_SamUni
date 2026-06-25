# ai/inference/chat_engine.py
import re
from src.utils.helpers import setup_logger

logger = setup_logger("ChatEngine")

class ChatEngine:
    def __init__(self):
        # الگوهای جامع فارسی/انگلیسی برای همه دستورات
        self.patterns = [
            # ========== قابلیت‌های آماری و تحلیلی قدیمی ==========
            (r".*\b(?:میانگین|average)\s+(وزن|weight)\b.*", "STAT:mean:weight"),
            (r".*\b(?:میانگین|average)\s+(خلوص|purity)\b.*", "STAT:mean:purity"),
            (r".*\b(?:میانگین|average)\s+(چگالی|density)\b.*", "STAT:mean:density"),
            (r".*\b(?:میانگین|average)\s+(عیوب|defects|نقص)\b.*", "STAT:mean:surface_defects"),

            (r".*\b(?:آمار توصیفی|describe|توصیف)\b.*", "STAT:DESCRIBE"),
            (r".*\b(?:نقاط پرت|outliers)\b.*", "ANALYSIS:OUTLIERS"),
            (r".*\b(?:نتیجه گیری|خلاصه|گزارش|analysis|result|conclusion)\b.*", "ANALYSIS:SUMMARY"),

            (r".*\b(?:مقایسه|compare)\s+(gold|طلا)\s+(?:و|and)\s+(platinum|پلاتین)\b.*", "COMPARE_METALS:Gold:Platinum"),
            (r".*\b(?:مقایسه|compare)\s+(gold|طلا)\s+(?:و|and)\s+(palladium|پالادیوم)\b.*", "COMPARE_METALS:Gold:Palladium"),
            (r".*\b(?:مقایسه|compare)\s+(platinum|پلاتین)\s+(?:و|and)\s+(palladium|پالادیوم)\b.*", "COMPARE_METALS:Platinum:Palladium"),

            # ========== نمودار کنترل ==========
            (r".*\b(?:نمودار کنترل|control chart)\s+(وزن|weight)\b.*", "CHART:weight"),
            (r".*\b(?:نمودار کنترل|control chart)\s+(خلوص|purity)\b.*", "CHART:purity"),
            (r".*\b(?:نمودار کنترل|control chart)\s+(چگالی|density)\b.*", "CHART:density"),
            (r".*\b(?:نمودار کنترل|control chart)\s+(عیوب|defects|نقص)\b.*", "CHART:surface_defects"),

            # ========== قابلیت‌های جدید ==========
            # ریسک خریدار / فروشنده
            (r".*\b(?:ریسک|risk)\s+(?:خریدار|buyer)\b.*", "RISK:BUY"),
            (r".*\b(?:ریسک|risk)\s+(?:فروشنده|seller)\b.*", "RISK:SELL"),
            (r".*\b(?:آیا\s+بخرم|should\s+I\s+buy|توصیه\s+خرید)\b.*", "RISK:BUY"),
            (r".*\b(?:آیا\s+بفروشم|should\s+I\s+sell|توصیه\s+فروش)\b.*", "RISK:SELL"),

            # نمونه‌گیری یک مرحله‌ای و دو مرحله‌ای
            (r".*\b(?:نمونه گیری یک مرحله ای|one-stage sampling)\b.*", "SAMPLING:ONE_STAGE"),
            (r".*\b(?:نمونه گیری دو مرحله ای|two-stage sampling)\b.*", "SAMPLING:TWO_STAGE"),
            (r".*\b(?:حجم نمونه|sample size)\b.*", "SAMPLING:SIZE"),

            # مقایسه با استاندارد (مثل «خلوص را با 0.99 مقایسه کن»)
            (r".*\b(?:مقایسه|compare)\s+(weight|وزن|purity|خلوص|density|چگالی|defects|عیوب)\s+با\s+(\d+\.?\d*)\b.*", "COMPARE_WITH_STD:{}:{}"),

            # ========== راهنما ==========
            (r".*\b(?:help|راهنما|راهنمایی)\b.*", "DEF:HELP"),
        ]

        self.definitions = {
            "HELP": "📋 **راهنمای کامل چت‌بات (فارسی/انگلیسی)**\n\n"
                    "• میانگین وزن / average weight\n"
                    "• آمار توصیفی / describe\n"
                    "• نقاط پرت / outliers\n"
                    "• نتیجه‌گیری کلی / conclusion\n"
                    "• مقایسه طلا و پلاتین / compare gold and platinum\n"
                    "• نمودار کنترل وزن / control chart for weight\n"
                    "• ریسک خریدار / risk buyer\n"
                    "• آیا بخرم؟ / should I buy?\n"
                    "• نمونه گیری یک مرحله ای / one-stage sampling\n"
                    "• نمونه گیری دو مرحله ای / two-stage sampling\n"
                    "• مقایسه خلوص با 0.99 / compare purity with 0.99",
        }
        logger.info("ChatEngine ready with all features (Persian/English)")

    def generate_response(self, prompt):
        prompt_lower = prompt.lower().strip()
        for pattern, action in self.patterns:
            match = re.search(pattern, prompt_lower, re.IGNORECASE)
            if match:
                if "COMPARE_WITH_STD" in action:
                    if len(match.groups()) >= 2:
                        feature = match.group(1)
                        value = match.group(2)
                        return f"COMPARE_WITH_STD:{feature}:{value}"
                return action
        return "DEF:UNKNOWN"