"""出来高急変シグナル スキャナー

東証の内国株(プライム/スタンダード/グロース)全銘柄について、
  - 前営業日の出来高・終値
  - 当日 9:00〜10:00 の出来高と 10:00 時点の株価
を Yahoo Finance(非公式・約20分遅延)から取得し、docs/data.json に書き出す。
しきい値での絞り込みは docs/index.html 側(ブラウザ)で行う。

結果は環境変数 SIGNAL_PASSWORD の合言葉で暗号化して保存する(閲覧者の限定のため)。
合言葉が未設定だとエラーで止まる。暗号化なしで保存したい時だけ --plain を付ける。

使い方:
    python scan.py            # 全銘柄
    python scan.py --limit 50 # 先頭50銘柄だけ(動作確認用)
    python scan.py --plain    # 暗号化しない(公開リポジトリには上げないこと)
"""
import argparse
import base64
import datetime as dt
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).parent
OUT = ROOT / "docs" / "data.json"
SYMBOLS_CACHE = ROOT / "symbols.csv"
JPX_PAGE = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
MARKETS = {
    "プライム(内国株式)": "プライム",
    "スタンダード(内国株式)": "スタンダード",
    "グロース(内国株式)": "グロース",
}
JST = "Asia/Tokyo"
WINDOW_START = dt.time(9, 0)   # 取引開始
WINDOW_END = dt.time(10, 0)    # 開始1時間後
BATCH = 200
KDF_ITERATIONS = 600_000


def encrypt(plaintext: bytes, password: str) -> dict:
    """合言葉から鍵を作り AES-256-GCM で暗号化する。docs/index.html 側で復号する。"""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

    salt, iv = os.urandom(16), os.urandom(12)
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt,
                     iterations=KDF_ITERATIONS).derive(password.encode("utf-8"))
    ct = AESGCM(key).encrypt(iv, plaintext, None)
    b64 = lambda b: base64.b64encode(b).decode("ascii")  # noqa: E731
    return {"enc": 1, "iter": KDF_ITERATIONS, "salt": b64(salt), "iv": b64(iv), "ct": b64(ct)}


def load_symbols() -> pd.DataFrame:
    """JPX公表の上場銘柄一覧を取得。失敗したら前回のキャッシュを使う。"""
    try:
        ua = {"User-Agent": "Mozilla/5.0"}
        page = requests.get(JPX_PAGE, timeout=60, headers=ua)
        page.raise_for_status()
        # ファイルの置き場所が変わることがあるため、一覧ページからリンクを探す
        m = re.search(r'href="([^"]*data_j\.xlsx?)"', page.text)
        if not m:
            raise RuntimeError("JPXのページに銘柄一覧ファイルのリンクが見つかりません")
        r = requests.get(requests.compat.urljoin(JPX_PAGE, m.group(1)), timeout=60, headers=ua)
        r.raise_for_status()
        df = pd.read_excel(io.BytesIO(r.content), dtype=str)
        df["市場・商品区分"] = df["市場・商品区分"].str.replace("（", "(").str.replace("）", ")")
        df = df[df["市場・商品区分"].isin(MARKETS)]
        out = pd.DataFrame({
            "code": df["コード"].str.strip(),
            "name": df["銘柄名"].str.strip(),
            "market": df["市場・商品区分"].map(MARKETS),
        })
        out.to_csv(SYMBOLS_CACHE, index=False, encoding="utf-8")
        return out
    except Exception as e:  # noqa: BLE001
        if SYMBOLS_CACHE.exists():
            print(f"[warn] JPX銘柄一覧の取得に失敗、キャッシュを使用: {e}", file=sys.stderr)
            return pd.read_csv(SYMBOLS_CACHE, dtype=str)
        raise


def download(tickers, threads=True, **kw) -> pd.DataFrame:
    for attempt in range(3):
        try:
            df = yf.download(tickers, group_by="ticker", threads=threads, progress=False,
                             auto_adjust=False, **kw)
            if df is not None and not df.empty:
                return df
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 取得失敗 (試行{attempt + 1}): {e}", file=sys.stderr)
        time.sleep(5 * (attempt + 1))
    return pd.DataFrame()


def field(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """(銘柄, 項目) の2段列から、項目1つを 銘柄×日時 の表として取り出す。"""
    return df.xs(name, axis=1, level=1)


def to_jst(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if index.tz is None:
        index = index.tz_localize("UTC")
    return index.tz_convert(JST)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="先頭N銘柄のみ(動作確認用)")
    ap.add_argument("--plain", action="store_true", help="暗号化せずに保存する")
    args = ap.parse_args()

    password = os.environ.get("SIGNAL_PASSWORD", "")
    if not password and not args.plain:
        sys.exit("環境変数 SIGNAL_PASSWORD(合言葉)が未設定です。"
                 "暗号化なしで保存する場合は --plain を付けてください。")

    symbols = load_symbols()
    if args.limit:
        symbols = symbols.head(args.limit)
    tickers = [c + ".T" for c in symbols["code"]]
    print(f"対象銘柄数: {len(tickers)}")

    vol1h_parts, price_parts, lastbar_parts = [], [], []
    dvol_parts, dclose_parts = [], []

    def fetch(chunk, threads=True):
        intra = download(chunk, threads=threads, period="1d", interval="5m")
        if not intra.empty:
            intra.index = to_jst(intra.index)
            t = intra.index.time
            win = intra[(t >= WINDOW_START) & (t < WINDOW_END)]
            if not win.empty:
                dates = win.index.date
                close = field(win, "Close")
                vol1h_parts.append(field(win, "Volume").groupby(dates).sum())
                price_parts.append(close.groupby(dates).last())
                # 各銘柄で最後に約定があった足の時刻
                lastbar_parts.append(close.apply(lambda s: s.last_valid_index()))

        daily = download(chunk, threads=threads, period="10d", interval="1d")
        if not daily.empty:
            if daily.index.tz is not None:
                daily.index = daily.index.tz_convert(JST).tz_localize(None)
            daily.index = daily.index.normalize()
            dvol_parts.append(field(daily, "Volume"))
            dclose_parts.append(field(daily, "Close"))
        time.sleep(1)

    def merged(parts):
        """分割取得した表を結合。空の列を捨て、再取得分(後ろ)を優先する。"""
        df = pd.concat(parts, axis=1).dropna(axis=1, how="all")
        return df.loc[:, ~df.columns.duplicated(keep="last")].sort_index()

    for i in range(0, len(tickers), BATCH):
        chunk = tickers[i:i + BATCH]
        print(f"  取得中 {i + 1}-{i + len(chunk)} / {len(tickers)}", flush=True)
        fetch(chunk)

    if not price_parts or not dclose_parts:
        sys.exit("データを取得できませんでした(Yahoo側の制限・障害の可能性)")

    # 取得に失敗した銘柄だけ、並列なしでもう一度試す
    got = set(merged(price_parts).columns) & set(merged(dclose_parts).columns)
    missing = [t for t in tickers if t not in got]
    if missing:
        print(f"  再取得 {len(missing)} 銘柄", flush=True)
        for i in range(0, len(missing), BATCH):
            fetch(missing[i:i + BATCH], threads=False)

    price = merged(price_parts)
    vol1h = merged(vol1h_parts).reindex(columns=price.columns)
    lastbar = pd.concat(lastbar_parts).dropna()
    dclose = merged(dclose_parts)
    dvol = merged(dvol_parts)

    day = max(vol1h.index)                        # 判定対象日
    prev_days = dvol.index[dvol.index.date < day]
    if len(prev_days) == 0:
        sys.exit("前営業日のデータがありません")
    prev = prev_days[-1]                          # 前営業日

    v1 = vol1h.loc[day]
    px = price.loc[day]
    pv = dvol.loc[prev]
    pc = dclose.loc[:prev].ffill().iloc[-1]

    rows = []
    for code, name, market in symbols.itertuples(index=False):
        tk = code + ".T"
        prev_vol, prev_close = pv.get(tk), pc.get(tk)
        v, p = v1.get(tk), px.get(tk)
        if pd.isna(prev_vol) or pd.isna(prev_close) or pd.isna(p) or pd.isna(v):
            continue  # 前日または当日に約定なし / データなし
        rows.append([code, name, market, int(prev_vol), int(v),
                     round(float(prev_close), 1), round(float(p), 1)])

    last = max(lastbar) if len(lastbar) else None
    data = {
        "date": day.isoformat(),
        "prev_date": prev.date().isoformat(),
        "window": f"{WINDOW_START:%H:%M}-{WINDOW_END:%H:%M}",
        "last_bar": last.strftime("%H:%M") if last is not None else None,
        "generated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M"),
        "total_symbols": len(tickers),
        "columns": ["code", "name", "market", "prev_volume", "volume_1h", "prev_close", "price"],
        "rows": rows,
    }
    OUT.parent.mkdir(exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if not args.plain:
        text = json.dumps(encrypt(text.encode("utf-8"), password))
    OUT.write_text(text, encoding="utf-8")
    print(f"完了: 判定日 {data['date']} / 前営業日 {data['prev_date']} / "
          f"有効 {len(rows)} 銘柄 / 最終足 {data['last_bar']} -> {OUT}")


if __name__ == "__main__":
    main()
