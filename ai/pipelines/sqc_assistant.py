# ai/pipelines/sqc_assistant.py
import numpy as np
import scipy.stats as stats
from ai.inference.chat_engine import ChatEngine
from src.utils.helpers import setup_logger

logger = setup_logger("SQCAssistant")

class SQCAssistant:
    def __init__(self):
        try:
            self.chat_engine = ChatEngine()
            logger.info("ChatEngine ready")
        except Exception as e:
            logger.error(f"ChatEngine failed: {e}")
            self.chat_engine = None
        self.data = None

    def set_context(self, df):
        self.data = df
        logger.info(f"Data loaded: {len(df)} rows")

    def answer_query(self, query):
        if self.data is None:
            return "⚠️ لطفاً ابتدا داده را از دکمه 'Load Metal Data' بارگذاری کنید."
        if self.chat_engine is None:
            return "⚠️ موتور چت در دسترس نیست."

        action = self.chat_engine.generate_response(query)

        # ---------- قابلیت‌های آماری قدیمی ----------
        if action.startswith("STAT:"):
            parts = action.split(":")
            if len(parts) == 3:
                _, stat, feature = parts
                if feature in self.data.columns:
                    if stat == "mean":
                        val = self.data[feature].mean()
                        return f"📊 میانگین {self._feature_name(feature)} = {val:.4f}"
                return f"ویژگی '{feature}' یافت نشد."
            elif action == "STAT:DESCRIBE":
                return self._format_describe()

        elif action == "ANALYSIS:OUTLIERS":
            return self._find_outliers()

        elif action == "ANALYSIS:SUMMARY":
            return self._generate_summary()

        elif action.startswith("COMPARE_METALS:"):
            _, metal1, metal2 = action.split(":")
            return self._compare_metals(metal1, metal2)

        # ---------- نمودار کنترل ----------
        elif action.startswith("CHART:"):
            return action

        # ---------- قابلیت‌های جدید ----------
        elif action in ("RISK:BUY", "RISK:SELL"):
            return self._risk_analysis(action)

        elif action.startswith("SAMPLING:"):
            method = action.split(":")[1]
            return self._sampling_analysis(method)

        elif action.startswith("COMPARE_WITH_STD:"):
            _, feature, target = action.split(":")
            try:
                target = float(target)
            except:
                return "مقدار هدف نامعتبر است."
            return self._compare_with_standard(feature, target)

        # ---------- کمک ----------
        elif action == "DEF:HELP":
            return self.chat_engine.definitions.get("HELP", "راهنما در دسترس نیست.")

        elif action == "DEF:UNKNOWN":
            return "❌ منظور شما را نفهمیدم. لطفاً جمله خود را واضح‌تر بگویید یا از 'راهنما' استفاده کنید."

        else:
            return "❌ درخواست نامشخص. از 'راهنما' استفاده کنید."

    # ==================== توابع کمکی ====================
    def _feature_name(self, feature):
        names = {
            "weight": "وزن",
            "purity": "خلوص",
            "density": "چگالی",
            "surface_defects": "عیوب سطحی",
            "length": "طول",
            "width": "عرض",
            "thickness": "ضخامت"
        }
        return names.get(feature, feature)

    def _format_describe(self):
        desc = self.data.describe().round(4)
        text = "📊 **آمار توصیفی داده‌ها:**\n\n"
        for col in desc.columns:
            text += f"🔹 **{self._feature_name(col)}:**\n"
            text += f"   - تعداد: {desc.loc['count', col]:.0f}\n"
            text += f"   - میانگین: {desc.loc['mean', col]:.4f}\n"
            text += f"   - انحراف معیار: {desc.loc['std', col]:.4f}\n"
            text += f"   - حداقل: {desc.loc['min', col]:.4f}\n"
            text += f"   - حداکثر: {desc.loc['max', col]:.4f}\n\n"
        return text

    def _find_outliers(self):
        text = "🚨 **نقاط پرت (Outliers) بر اساس روش IQR:**\n\n"
        features = ['weight', 'purity', 'density', 'surface_defects']
        for f in features:
            Q1 = self.data[f].quantile(0.25)
            Q3 = self.data[f].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers = self.data[(self.data[f] < lower) | (self.data[f] > upper)]
            if len(outliers) > 0:
                text += f"• {self._feature_name(f)}: **{len(outliers)}** نقطه پرت (محدوده مجاز: {lower:.3f} تا {upper:.3f})\n"
            else:
                text += f"• {self._feature_name(f)}: ✅ هیچ نقطه پرتی یافت نشد.\n"
        return text

    def _generate_summary(self):
        text = "📈 **گزارش تحلیلی و نتیجه‌گیری:**\n\n"
        avg_purity = self.data['purity'].mean()
        avg_defects = self.data['surface_defects'].mean()
        if avg_purity > 0.99:
            text += "✅ **خلوص فلزات بسیار بالاست** (میانگین > 0.99)، نشان‌دهنده کیفیت عالی.\n"
        elif avg_purity > 0.95:
            text += "⚠️ **خلوص فلزات در سطح خوبی است** اما برخی نمونه‌ها نیاز به بررسی دارند.\n"
        else:
            text += "❌ **میانگین خلوص پایین است**، فرآیند تصفیه نیاز به بهبود دارد.\n"
        if avg_defects < 1:
            text += "✅ **تعداد عیوب سطحی بسیار کم**، کنترل کیفیت سطح مطلوب است.\n"
        elif avg_defects < 3:
            text += "⚠️ **عیوب سطحی در حد متوسط**، می‌توان با کنترل فرآیند بهبود داد.\n"
        else:
            text += "❌ **عیوب سطحی زیاد است**، خط تولید نیاز به بازبینی دارد.\n"
        metals_count = self.data['type'].value_counts()
        text += "\n📊 **ترکیب فلزات:**\n"
        for metal, cnt in metals_count.items():
            text += f"   - {metal}: {cnt} نمونه ({cnt/len(self.data)*100:.1f}%)\n"
        text += "\n💡 **توصیه نهایی:**\n"
        if avg_purity > 0.99 and avg_defects < 2:
            text += "فرآیند تولید در وضعیت **عالی** قرار دارد. ادامه روند کنونی توصیه می‌شود.\n"
        elif avg_purity > 0.98:
            text += "فرآیند **نسبتاً خوب** است. تمرکز بر کاهش عیوب سطحی می‌تواند کیفیت را بهبود دهد.\n"
        else:
            text += "بهبود فرآیند تصفیه و کنترل عیوب **ضروری** است. تحلیل علل ریشه‌ای توصیه می‌شود.\n"
        return text

    def _compare_metals(self, metal1, metal2):
        df1 = self.data[self.data['type'] == metal1]
        df2 = self.data[self.data['type'] == metal2]
        if len(df1) == 0 or len(df2) == 0:
            return f"⚠️ داده کافی برای مقایسه {metal1} و {metal2} وجود ندارد."
        text = f"🔍 **مقایسه {metal1} و {metal2}:**\n\n"
        features = ['weight', 'purity', 'density', 'surface_defects']
        for f in features:
            m1 = df1[f].mean()
            m2 = df2[f].mean()
            diff = m1 - m2
            direction = "بیشتر" if diff > 0 else "کمتر"
            text += f"• {self._feature_name(f)}: {metal1} = {m1:.3f}، {metal2} = {m2:.3f}\n  (اختلاف {abs(diff):.3f}، {metal1} {direction} دارد.)\n"
        return text

    # ---------- قابلیت‌های جدید ----------
    def _risk_analysis(self, action_type):
        avg_purity = self.data['purity'].mean()
        avg_defects = self.data['surface_defects'].mean()
        avg_weight = self.data['weight'].mean()
        metal_counts = self.data['type'].value_counts()
        total_samples = len(self.data)
        weight_cv = self.data['weight'].std() / avg_weight if avg_weight > 0 else 0
        PURITY_GOOD = 0.99
        DEFECTS_GOOD = 2
        risk_score = 0
        if avg_purity >= PURITY_GOOD:
            risk_score += 40
        else:
            risk_score += 20
        if avg_defects <= DEFECTS_GOOD:
            risk_score += 30
        else:
            risk_score += 10
        if weight_cv < 0.1:
            risk_score += 20
        else:
            risk_score += 5
        if 'Gold' in metal_counts and metal_counts['Gold'] > total_samples * 0.3:
            risk_score += 10

        if action_type == "RISK:BUY":
            if risk_score >= 70:
                rec = "✅ خرید توصیه می‌شود (ریسک کم)"
            elif risk_score >= 50:
                rec = "⚠️ خرید با احتیاط انجام شود (ریسک متوسط)"
            else:
                rec = "❌ خرید توصیه نمی‌شود (ریسک بالا)"
            return f"📈 **تحلیل ریسک خریدار**\nامتیاز کیفیت: {risk_score}/100\n{rec}\n\nجزئیات:\n- میانگین خلوص: {avg_purity:.4f}\n- میانگین عیوب: {avg_defects:.2f}\n- پایداری وزن: {weight_cv:.3f}"
        else:  # RISK:SELL
            if risk_score >= 70:
                rec = "✅ فروش در شرایط فعلی مناسب است"
            elif risk_score >= 50:
                rec = "⚠️ منتظر بهبود کیفیت باشید"
            else:
                rec = "❌ فروش فوری توصیه نمی‌شود"
            return f"📉 **تحلیل ریسک فروشنده**\nامتیاز کیفیت: {risk_score}/100\n{rec}\n\nجزئیات مشابه بالا."

    def _sampling_analysis(self, method):
        if len(self.data) < 2:
            return "داده کافی برای تحلیل نمونه‌گیری وجود ندارد."
        std_purity = self.data['purity'].std()
        if std_purity == 0:
            std_purity = 0.001
        confidence = 0.95
        z = stats.norm.ppf(1 - (1 - confidence) / 2)
        precision = 0.005
        required_n = int(np.ceil((z**2 * std_purity**2) / precision**2))

        if method == "ONE_STAGE":
            if required_n <= len(self.data):
                return f"🎯 **نمونه‌گیری یک مرحله‌ای**\nبرای برآورد میانگین خلوص با دقت {precision} و اطمینان 95%، حجم نمونه مورد نیاز: {required_n}.\nداده فعلی شما {len(self.data)} نمونه دارد که {'کافی است' if len(self.data) >= required_n else 'کافی نیست'}."
            else:
                return f"⚠️ داده فعلی ({len(self.data)} نمونه) کافی نیست. حداقل {required_n} نمونه نیاز است."
        elif method == "TWO_STAGE":
            first_stage_n = min(30, len(self.data))
            first_std = self.data['purity'].iloc[:first_stage_n].std()
            if first_std == 0:
                first_std = 0.001
            required_n2 = int(np.ceil((z**2 * first_std**2) / precision**2))
            return f"🔬 **نمونه‌گیری دو مرحله‌ای**\nمرحله اول: {first_stage_n} نمونه (انحراف معیار اولیه: {first_std:.5f})\nحجم نمونه نهایی برآورد شده: {required_n2}\nنتیجه: {'داده فعلی کافی است' if len(self.data) >= required_n2 else f'نیاز به {required_n2 - len(self.data)} نمونه اضافی دارید.'}"
        elif method == "SIZE":
            return f"📏 **تعیین حجم نمونه**\nبرای برآورد میانگین خلوص با دقت {precision} و اطمینان 95%، حجم نمونه مورد نیاز: {required_n}.\nداده فعلی شما: {len(self.data)} نمونه."
        else:
            return "روش نمونه‌گیری پشتیبانی نمی‌شود."

    def _compare_with_standard(self, feature, target_value):
        feat_map = {"وزن": "weight", "خلوص": "purity", "چگالی": "density", "عیوب": "surface_defects"}
        if feature in feat_map:
            feature = feat_map[feature]
        if feature not in self.data.columns:
            return f"ویژگی '{feature}' در داده وجود ندارد."
        sample_mean = self.data[feature].mean()
        sample_std = self.data[feature].std()
        n = len(self.data)
        t_stat, p_value = stats.ttest_1samp(self.data[feature], target_value)
        if p_value < 0.05:
            result = f"✅ تفاوت معنی‌دار: میانگین {feature} ({sample_mean:.4f}) با مقدار هدف ({target_value}) متفاوت است (p-value = {p_value:.4f})."
        else:
            result = f"❌ تفاوت معنی‌دار نیست: میانگین {feature} ({sample_mean:.4f}) با مقدار هدف ({target_value}) اختلاف معنی‌داری ندارد (p-value = {p_value:.4f})."
        return f"📊 **مقایسه با استاندارد**\n{result}\nانحراف معیار: {sample_std:.4f}\nتعداد نمونه: {n}"