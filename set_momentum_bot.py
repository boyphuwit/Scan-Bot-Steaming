"""
SET Momentum Bot -> Telegram
  evening : รันหลังตลาดปิด (16:45) คัดหุ้น Evening Setup เป็น watchlist พรุ่งนี้
  morning : รัน ~10:40 ยืนยันหุ้นใน watchlist ที่ทะลุ High เมื่อวานพร้อมวอลุ่ม

ใช้:  python set_momentum_bot.py evening
      python set_momentum_bot.py morning
ENV:  TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
หมายเหตุ: ข้อมูล Yahoo ของ SET ดีเลย์ ~15 นาที และไม่มี %Buy
          จึงใช้ "ปิดใกล้ High" (evening) และ "ราคา > VWAP" (morning) แทน
"""
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

TZ = ZoneInfo("Asia/Bangkok")

# ---------- เกณฑ์ (ปรับได้) ----------
EVENING = dict(
    min_change=2.0,        # % Change ≥
    min_value=20e6,        # มูลค่าซื้อขาย ≥ 20 ล้านบาท
    min_vol_ratio=1.5,     # Volume / Avg 5d ≥ 150%
    min_price=1.0,         # ตัดหุ้นต่ำกว่า 1 บาท
    min_close_pos=0.6,     # ปิดอยู่ช่วงบน 40% ของแท่ง (แทน %Buy)
    rsi_min=55, rsi_max=85,   # momentum breakout มัก RSI 70-85
    ema=25,
)
MORNING = dict(
    min_change=1.0,        # % Change ≥ เทียบปิดเมื่อวาน
    min_value=5e6,         # มูลค่าสะสม ≥ 5 ล้านบาท
    min_vol_ratio=0.4,     # วอลุ่มสะสม ≥ 40% ของ Avg 5d
    max_gap=3.0,           # gap เปิดไม่เกิน 3%
    max_stop_pct=4.0,      # stop ไม่เกิน 4%
)
TOP_N = 10


def load_tickers():
    path = Path(__file__).with_name("tickers.txt")
    syms = [l.strip().upper() for l in path.read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    return sorted(set(syms))


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def daily_data(symbols):
    tk = [f"{s}.BK" for s in symbols]
    df = yf.download(tk, period="6mo", interval="1d", group_by="ticker",
                     auto_adjust=False, progress=False, threads=True)
    out = {}
    for s in symbols:
        try:
            d = df[f"{s}.BK"].dropna(subset=["Close"])
        except KeyError:
            continue
        if len(d) >= 40:
            out[s] = d
    return out


def evening_scan(data, today_only=True):
    """คืนรายชื่อหุ้นผ่าน Evening Setup ของแท่งล่าสุดที่ปิดแล้ว"""
    today = datetime.now(TZ).date()
    hits = []
    for s, d in data.items():
        d = d.copy()
        if not today_only and d.index[-1].date() == today:
            d = d.iloc[:-1]          # morning: ใช้แท่งเมื่อวาน ตัดแท่งวันนี้ออก
        if len(d) < 30:
            continue
        if today_only and d.index[-1].date() != today:
            continue                 # วันหยุด / ข้อมูลยังไม่อัปเดต
        c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
        last, prev = c.iloc[-1], c.iloc[-2]
        chg = (last / prev - 1) * 100
        value = last * v.iloc[-1]
        avg5 = v.iloc[-6:-1].mean()
        vol_ratio = v.iloc[-1] / avg5 if avg5 else 0
        rng = h.iloc[-1] - l.iloc[-1]
        pos = (last - l.iloc[-1]) / rng if rng else 1
        ema = c.ewm(span=EVENING["ema"], adjust=False).mean().iloc[-1]
        r = rsi(c).iloc[-1]
        e = EVENING
        if (chg >= e["min_change"] and value >= e["min_value"]
                and vol_ratio >= e["min_vol_ratio"] and last >= e["min_price"]
                and pos >= e["min_close_pos"] and last > ema
                and e["rsi_min"] <= r <= e["rsi_max"]):
            hits.append(dict(sym=s, close=last, chg=chg, value=value,
                             vol_ratio=vol_ratio, rsi=r, high=h.iloc[-1],
                             low=l.iloc[-1], avg5=avg5))
    return sorted(hits, key=lambda x: x["vol_ratio"] * x["chg"], reverse=True)


def morning_scan(watch):
    if not watch:
        return []
    today = datetime.now(TZ).date()
    tk = [f"{w['sym']}.BK" for w in watch]
    df = yf.download(tk, period="1d", interval="5m", group_by="ticker",
                     auto_adjust=False, progress=False, threads=True)
    hits = []
    for w in watch:
        try:
            d = df[f"{w['sym']}.BK"].dropna(subset=["Close"])
        except KeyError:
            continue
        d = d[[ts.astimezone(TZ).date() == today for ts in d.index]]
        if d.empty:
            continue
        op, last = d["Open"].iloc[0], d["Close"].iloc[-1]
        vol = d["Volume"].sum()
        value = (d["Close"] * d["Volume"]).sum()
        vwap = value / vol if vol else last
        prev = w["close"]
        chg = (last / prev - 1) * 100
        gap = (op / prev - 1) * 100
        m = MORNING
        if (chg >= m["min_change"] and value >= m["min_value"]
                and vol >= m["min_vol_ratio"] * w["avg5"]
                and gap <= m["max_gap"] and last > w["high"] and last >= vwap):
            stop = max(w["low"], last * (1 - m["max_stop_pct"] / 100))
            risk = last - stop
            hits.append(dict(sym=w["sym"], last=last, chg=chg, gap=gap,
                             value=value, stop=stop, t1=last + 1.5 * risk,
                             t2=last + 3 * risk, prev_high=w["high"]))
    return sorted(hits, key=lambda x: x["chg"], reverse=True)


def send(text):
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print(text)
        return
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data=dict(chat_id=chat, text=text, parse_mode="HTML",
                                disable_web_page_preview=True), timeout=20)
    r.raise_for_status()


def fmt_evening(hits):
    date = datetime.now(TZ).strftime("%d/%m/%Y")
    if not hits:
        return f"🌙 <b>Evening Setup {date}</b>\nไม่มีหุ้นผ่านเกณฑ์วันนี้"
    lines = [f"🌙 <b>Evening Setup {date}</b> — watchlist พรุ่งนี้", ""]
    for x in hits[:TOP_N]:
        lines.append(
            f"<b>{x['sym']}</b> {x['close']:.2f} (+{x['chg']:.1f}%)\n"
            f"  Vol {x['vol_ratio']*100:.0f}% | มูลค่า {x['value']/1e6:.0f}M | RSI {x['rsi']:.0f}\n"
            f"  High {x['high']:.2f} / Low {x['low']:.2f}")
    lines.append("\nพรุ่งนี้ 10:40 จะยืนยันตัวที่ทะลุ High อีกครั้ง")
    return "\n".join(lines)


def fmt_morning(hits, n_watch):
    t = datetime.now(TZ).strftime("%d/%m %H:%M")
    if not hits:
        return f"☀️ <b>Morning Confirm {t}</b>\nwatchlist {n_watch} ตัว ยังไม่มีตัวไหนผ่านเกณฑ์ — รอก่อน"
    lines = [f"☀️ <b>Morning Confirm {t}</b> (ดีเลย์ ~15 นาที)", ""]
    for x in hits[:TOP_N]:
        lines.append(
            f"✅ <b>{x['sym']}</b> {x['last']:.2f} (+{x['chg']:.1f}%, gap {x['gap']:+.1f}%)\n"
            f"  ทะลุ High เมื่อวาน {x['prev_high']:.2f} | มูลค่า {x['value']/1e6:.1f}M\n"
            f"  🛑 Stop {x['stop']:.2f} | 🎯 {x['t1']:.2f} / {x['t2']:.2f}")
    lines.append("\nใช้คัดกรองเท่านั้น ตรวจกราฟ/Bid-Offer ก่อนซื้อ")
    return "\n".join(lines)


def main():
    mode = (sys.argv[1] if len(sys.argv) > 1 else "evening").lower()
    if datetime.now(TZ).weekday() >= 5:
        print("weekend - skip")
        return
    data = daily_data(load_tickers())
    if mode == "evening":
        send(fmt_evening(evening_scan(data, today_only=True)))
    elif mode == "morning":
        watch = evening_scan(data, today_only=False)
        send(fmt_morning(morning_scan(watch), len(watch)))
    else:
        sys.exit("mode ต้องเป็น evening หรือ morning")


if __name__ == "__main__":
    main()
