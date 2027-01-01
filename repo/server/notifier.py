"""Notifier: Windows beep + Bale messenger."""
import os
import sys


def notify_sound(action: str, p: float, entry: float, fire: bool):
    """Beep on Windows when a signal fires."""
    if sys.platform != "win32":
        return
    try:
        import winsound
        if fire:
            for _ in range(3):
                winsound.Beep(1200, 150)
                winsound.Beep(900, 100)
        else:
            winsound.Beep(600, 150)
    except Exception as e:
        print(f"[notify_sound] {e}")


def notify_bale(action: str, p: float, entry: float,
                tp: float, sl: float, fire: bool,
                extra: str = ""):
    """
    ارسال پیام به پیام‌رسان بله.
    نیاز به متغیرهای محیطی:
        BALE_BOT_TOKEN
        BALE_CHAT_ID
    """
    token = os.getenv("BALE_BOT_TOKEN")
    chat_id = os.getenv("BALE_CHAT_ID")
    if not token or not chat_id:
        return False

    try:
        import requests
        star = "★ FIRE" if fire else "پیش‌بینی"
        text = (
            f"*{star} — {action}*\n"
            f"`p_success: {p:.3f}`\n"
            f"`entry: {entry:.5f}`\n"
            f"`TP: {tp:.5f}`\n"
            f"`SL: {sl:.5f}`\n"
            f"{extra}"
        )
        r = requests.post(
            f"https://tapi.bale.ai/bot{token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "Markdown",
            },
            timeout=10,
        )
        return r.status_code == 200
    except Exception as e:
        print(f"[notify_bale] {e}")
        return False


# نام قدیمی را نگه می‌داریم تا کدهای قبلی نشکنند
notify_telegram = notify_bale