"""Alert dispatcher — console (always), optional email & Telegram.

Set credentials via .env (SMTP_*, TELEGRAM_*). Channels are configured in
config.yaml under `alerts.channels`.
"""
from __future__ import annotations
import os
import smtplib
from email.message import EmailMessage
from typing import Iterable
import pandas as pd
from loguru import logger
import httpx


def _format_alert_lines(buys: pd.DataFrame, threshold: float) -> list[str]:
    high = buys[buys["confidence"] >= threshold]
    lines = []
    for _, r in high.iterrows():
        lines.append(
            f"{r['ticker']:<10} {r['signal']} @ ৳{r['close']:.1f} "
            f"→ ৳{r['target_price']:.1f}  conf={r['confidence']:.0f} "
            f"risk={r.get('risk_level','—')}  ({r.get('reasoning','')})"
        )
    return lines


def send_alerts(cfg, buys: pd.DataFrame) -> None:
    if not cfg.alerts.enabled or buys.empty:
        return
    lines = _format_alert_lines(buys, cfg.alerts.min_confidence_for_alert)
    if not lines:
        return
    msg = "🟢 DSE AI Trader — High-Confidence Picks\n\n" + "\n".join(lines)

    channels = list(cfg.alerts.channels)
    if "console" in channels:
        for ln in lines:
            logger.info(f"ALERT  {ln}")

    if "email" in channels:
        try:
            _send_email(msg)
        except Exception as e:
            logger.warning(f"Email alert failed: {e}")

    if "telegram" in channels:
        try:
            _send_telegram(msg)
        except Exception as e:
            logger.warning(f"Telegram alert failed: {e}")


def _send_email(body: str) -> None:
    host = os.getenv("SMTP_HOST"); port = int(os.getenv("SMTP_PORT", 587))
    user = os.getenv("SMTP_USER"); pwd = os.getenv("SMTP_PASS")
    to = os.getenv("ALERT_TO")
    if not all([host, user, pwd, to]):
        return
    em = EmailMessage()
    em["Subject"] = "DSE AI Trader — Daily picks"
    em["From"] = user; em["To"] = to
    em.set_content(body)
    with smtplib.SMTP(host, port) as s:
        s.starttls()
        s.login(user, pwd)
        s.send_message(em)


def _send_telegram(body: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    httpx.post(url, json={"chat_id": chat, "text": body}, timeout=10)
