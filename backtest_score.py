"""
スコアの「実際の的中率」を検証するバックテストスクリプト(一度きりの分析用)

目的:
monitor.py / Pine Script版と同じ考え方でスコアを計算し、
過去1年分の実データで「スコアが高かった日、実際にその日はどう動いたか」
を集計する。これにより、スコアが単なる理屈上の設計ではなく、
実際に意味のある的中率を持つのかを検証する。

「プラスで終わる」の定義は2種類を併記する:
  A) 当日始値 → 当日終値でプラスかどうか(寄り付き後、さらに伸びたか)
  B) 前日終値 → 当日終値でプラスかどうか(ギャップ込みで前日比プラスか)
"""

import yfinance as yf
import pandas as pd
import numpy as np

TARGETS = {
    "MBLY": {
        "primary": ["SPY", "QQQ", "ARKQ"],
        "secondary": ["INTC"],
    },
    "RDW": {
        "primary": ["ARKX", "RKLB", "ARKQ"],
        "secondary": ["PL"],
    },
}

PERIOD = "1y"


# ==========================================
# スコア化関数(Pine Script版と同じロジック)
# ==========================================

def gap_score(gap):
    if gap >= 5:
        return 15
    elif gap >= 3:
        return 10
    elif gap >= 1:
        return 5
    elif gap <= -3:
        return -10
    return 0


def primary_score(avg_gap):
    if avg_gap >= 2:
        return 10
    elif avg_gap >= 0.5:
        return 5
    elif avg_gap <= -2:
        return -5
    return 0


def secondary_score(avg_gap):
    if avg_gap >= 2:
        return 5
    elif avg_gap >= 0.5:
        return 3
    elif avg_gap <= -2:
        return -3
    return 0


def volume_score(ratio):
    if pd.isna(ratio):
        return 0
    if ratio >= 2.0:
        return 10
    elif ratio >= 1.5:
        return 5
    elif ratio < 0.5:
        return -5
    return 0


def vix_score(vix_change):
    if vix_change >= 5:
        return -10
    elif vix_change >= 2:
        return -5
    elif vix_change <= -3:
        return 5
    return 0


def ma_score(dev_pct):
    if pd.isna(dev_pct):
        return 0
    if dev_pct >= 15:
        return 5
    elif dev_pct >= 3:
        return 10
    elif dev_pct >= 0:
        return 5
    elif dev_pct <= -5:
        return -10
    return 0


def rsi_score(rsi):
    if pd.isna(rsi):
        return 0
    if rsi >= 70:
        return 3
    elif rsi >= 50:
        return 10
    elif rsi >= 30:
        return 0
    return -5


def macd_score(hist, prev_hist):
    if pd.isna(hist) or pd.isna(prev_hist):
        return 0
    if hist > 0 and hist > prev_hist:
        return 10
    elif hist > 0:
        return 5
    elif hist <= 0 and hist > prev_hist:
        return 0
    return -10


def pdh_score(pct_from_pdh):
    if pd.isna(pct_from_pdh):
        return 0
    if pct_from_pdh >= 0:
        return 10
    elif pct_from_pdh >= -2:
        return 5
    elif pct_from_pdh <= -5:
        return -5
    return 0


def rating(score):
    if score >= 65:
        return "強い買い"
    elif score >= 55:
        return "買い"
    elif score >= 45:
        return "中立"
    return "見送り"


# ==========================================
# データ取得・指標計算
# ==========================================

def fetch_ohlcv(symbol: str) -> "pd.DataFrame | None":
    try:
        hist = yf.Ticker(symbol).history(period=PERIOD, interval="1d")
        if hist is None or hist.empty:
            return None
        hist.index = hist.index.tz_localize(None).normalize()
        return hist
    except Exception as e:
        print(f"  [警告] {symbol} の取得に失敗: {e}")
        return None


def compute_rsi(close: "pd.Series", period: int = 14) -> "pd.Series":
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_macd_hist(close: "pd.Series") -> "pd.Series":
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    return macd_line - signal_line


def gap_series(hist: "pd.DataFrame") -> "pd.Series":
    """当日始値が前日終値から何%ギャップしたか"""
    return (hist["Open"] - hist["Close"].shift(1)) / hist["Close"].shift(1) * 100


# ==========================================
# バックテスト本体
# ==========================================

def backtest_symbol(symbol: str, primary: list, secondary: list, all_data: dict) -> "pd.DataFrame":
    hist = all_data[symbol]
    df = pd.DataFrame(index=hist.index)

    df["gap"] = gap_series(hist)

    primary_gaps = pd.concat([gap_series(all_data[s]) for s in primary if s in all_data], axis=1)
    df["primary_avg"] = primary_gaps.mean(axis=1)

    secondary_gaps = pd.concat([gap_series(all_data[s]) for s in secondary if s in all_data], axis=1)
    df["secondary_avg"] = secondary_gaps.mean(axis=1)

    prev_volume = hist["Volume"].shift(1)
    avg_volume_20 = hist["Volume"].shift(1).rolling(20).mean()
    df["vol_ratio"] = prev_volume / avg_volume_20

    if "VIX" in all_data:
        df["vix_change"] = gap_series(all_data["VIX"])
    else:
        df["vix_change"] = 0

    ma50 = hist["Close"].shift(1).rolling(50).mean()
    df["ma_dev"] = (hist["Close"].shift(1) - ma50) / ma50 * 100

    rsi = compute_rsi(hist["Close"])
    df["rsi"] = rsi.shift(1)

    macd_hist_series = compute_macd_hist(hist["Close"])
    df["macd_hist"] = macd_hist_series.shift(1)
    df["macd_hist_prev"] = macd_hist_series.shift(2)

    prev_high = hist["High"].shift(1)
    df["pdh_pct"] = (hist["Open"] - prev_high) / prev_high * 100

    # ---- スコア計算 ----
    raw = (
        df["gap"].apply(gap_score)
        + df["primary_avg"].apply(primary_score)
        + df["secondary_avg"].apply(secondary_score)
        + df["vol_ratio"].apply(volume_score)
        + df["vix_change"].apply(vix_score)
        + df["ma_dev"].apply(ma_score)
        + df["rsi"].apply(rsi_score)
        + df.apply(lambda r: macd_score(r["macd_hist"], r["macd_hist_prev"]), axis=1)
        + df["pdh_pct"].apply(pdh_score)
    )
    df["score"] = (50 + raw).clip(20, 80)
    df["rating"] = df["score"].apply(rating)

    # ---- 結果(その日、実際にどう動いたか) ----
    df["positive_open_to_close"] = hist["Close"] > hist["Open"]

    return df.dropna(subset=["score"])


def summarize(df: "pd.DataFrame", symbol: str) -> str:
    lines = [f"■ {symbol}", "-" * 60]

    total_days = len(df)
    base_rate_a = df["positive_open_to_close"].mean() * 100
    lines.append(f"検証対象: {total_days}日間")
    lines.append(f"全体のベースレート(始値→終値プラス): {base_rate_a:.1f}%")
    lines.append("")

    buckets = [
        ("見送り (20-44)", df[df["score"] < 45]),
        ("中立 (45-54)", df[(df["score"] >= 45) & (df["score"] < 55)]),
        ("買い (55-64)", df[(df["score"] >= 55) & (df["score"] < 65)]),
        ("強い買い (65-80)", df[df["score"] >= 65]),
    ]

    lines.append(f"{'区分':<18}{'日数':>6}{'始値→終値プラス':>18}")
    for label, sub in buckets:
        n = len(sub)
        if n == 0:
            lines.append(f"{label:<18}{n:>6}{'N/A':>18}")
            continue
        rate_a = sub["positive_open_to_close"].mean() * 100
        lines.append(f"{label:<18}{n:>6}{rate_a:>17.1f}%")

    lines.append("")
    return "\n".join(lines)


# ==========================================
# メール送信
# ==========================================

def send_email_if_configured(subject: str, body: str):
    import os
    import smtplib
    from email.mime.text import MIMEText
    from email.mime.multipart import MIMEMultipart

    gmail_address = os.environ.get("GMAIL_ADDRESS")
    gmail_app_password = os.environ.get("GMAIL_APP_PASSWORD")
    notify_to = os.environ.get("NOTIFY_TO")

    if not (gmail_address and gmail_app_password and notify_to):
        print("(メール設定が見つからないため、メール送信はスキップします)")
        return

    msg = MIMEMultipart()
    msg["From"] = gmail_address
    msg["To"] = notify_to
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(gmail_address, gmail_app_password)
        server.sendmail(gmail_address, notify_to, msg.as_string())
    print("バックテスト結果をメール送信しました。")


# ==========================================
# メイン処理
# ==========================================

def main():
    all_symbols = set(["VIX"])
    for sym, cfg in TARGETS.items():
        all_symbols.add(sym)
        all_symbols.update(cfg["primary"])
        all_symbols.update(cfg["secondary"])

    print(f"データ取得中: {sorted(all_symbols)}")
    all_data = {}
    for s in all_symbols:
        # VIXはyfinance上では ^VIX
        fetch_sym = "^VIX" if s == "VIX" else s
        h = fetch_ohlcv(fetch_sym)
        if h is not None:
            all_data[s] = h

    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("モメンタムスコア バックテスト結果(過去1年)")
    report_lines.append("=" * 60)
    report_lines.append("")
    report_lines.append("★見方★")
    report_lines.append("・「始値→終値プラス」= 寄り付き後、さらに上昇して終えた日の割合")
    report_lines.append("  (定義: 当日終値 > 当日始値)")
    report_lines.append("・「全体のベースレート」と比べて、スコアが高い区分の数値が")
    report_lines.append("  明確に上回っていれば、スコアに実際の意味があると言える")
    report_lines.append("")

    for symbol, cfg in TARGETS.items():
        df = backtest_symbol(symbol, cfg["primary"], cfg["secondary"], all_data)
        report_lines.append(summarize(df, symbol))

    report_lines.append("=" * 60)
    report_lines.append("※過去1年の統計であり、将来を保証するものではありません。")
    report_lines.append("=" * 60)

    report = "\n".join(report_lines)
    print(report)

    send_email_if_configured(
        subject="【バックテスト】モメンタムスコアの的中率検証",
        body=report,
    )


if __name__ == "__main__":
    main()
