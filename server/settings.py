"""تنظیمات حساب و ریسک برای محاسبه‌ی حجم پوزیشن."""
ACCOUNT_BALANCE_USD = 1000.0
RISK_PERCENT_PER_TRADE = 1.0       # ۱٪ ریسک هر معامله
LEVERAGE = 100                      # لوریج حساب
MAX_TOTAL_RISK_PERCENT = 5.0        # حداکثر ۵٪ ریسک هم‌زمان
MAX_CONCURRENT_POSITIONS = 5        # حداکثر ۵ پوزیشن باز
DEFAULT_PAIR = "EURUSD"

# ── Phase 5: PA research terminal (paper trading record) ──────────
PA_SYMBOL = "EURUSD=X"     # فقط برای دریافت داده؛ هیچ سفارشی ثبت نمی‌شود
PA_INTERVAL = "15m"
PA_PERIOD = "60d"
STALE_MINUTES = 30         # کندل آخر کهنه‌تر از این ⇒ چرخه‌ی تولید متوقف
DAILY_LOSS_LIMIT_R = -3.0  # مجموع R خالص خروج‌های امروز ≤ این ⇒ توقف ثبت fire