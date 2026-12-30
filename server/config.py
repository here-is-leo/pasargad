"""تنظیمات حساب و ریسک برای محاسبه‌ی حجم پوزیشن."""
ACCOUNT_BALANCE_USD = 1000.0
RISK_PERCENT_PER_TRADE = 1.0       # ۱٪ ریسک هر معامله
LEVERAGE = 100                      # لوریج حساب
MAX_TOTAL_RISK_PERCENT = 5.0        # حداکثر ۵٪ ریسک هم‌زمان
MAX_CONCURRENT_POSITIONS = 5        # حداکثر ۵ پوزیشن باز
DEFAULT_PAIR = "EURUSD"