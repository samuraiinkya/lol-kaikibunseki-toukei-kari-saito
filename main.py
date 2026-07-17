# -*- coding: utf-8 -*-
"""
LoL 勝率要因分析サイト
Riot ID (ゲーム名#タグ) から直近のソロランク試合を取得し、
重回帰分析で勝率に効いているスタッツを特定する。AIは不使用(純粋な統計計算)。
"""
import os
import json
import time
import asyncio
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

RIOT_API_KEY = os.environ.get("RIOT_API_KEY", "")
BASE_DIR = Path(__file__).parent

# プラットフォーム → リージョナルルーティング
REGION_CLUSTER = {
    "jp1": "asia", "kr": "asia",
    "na1": "americas", "br1": "americas", "la1": "americas", "la2": "americas",
    "euw1": "europe", "eun1": "europe", "tr1": "europe", "ru": "europe",
    "oc1": "sea", "ph2": "sea", "sg2": "sea", "th2": "sea", "tw2": "sea", "vn2": "sea",
}

app = FastAPI(title="LoL WinRate Analyzer")

# 簡易キャッシュ {key: (timestamp, data)}
_cache: dict = {}
CACHE_TTL = 600


def cache_get(key):
    v = _cache.get(key)
    if v and time.time() - v[0] < CACHE_TTL:
        return v[1]
    return None


def cache_set(key, data):
    _cache[key] = (time.time(), data)


async def riot_get(client: httpx.AsyncClient, url: str):
    r = await client.get(url, headers={"X-Riot-Token": RIOT_API_KEY})
    if r.status_code == 429:
        retry = int(r.headers.get("Retry-After", "10"))
        await asyncio.sleep(min(retry, 30))
        r = await client.get(url, headers={"X-Riot-Token": RIOT_API_KEY})
    if r.status_code == 404:
        raise HTTPException(404, "プレイヤーまたは試合が見つかりません。名前とタグ、地域を確認してください。")
    if r.status_code in (401, 403):
        raise HTTPException(502, "Riot APIキーが無効か期限切れです(開発用キーは24時間で失効)。")
    r.raise_for_status()
    return r.json()


async def fetch_games(game_name: str, tag_line: str, platform: str, count: int):
    cluster = REGION_CLUSTER.get(platform, "asia")
    async with httpx.AsyncClient(timeout=15) as client:
        acct = await riot_get(
            client,
            f"https://{cluster}.api.riotgames.com/riot/account/v1/accounts/by-riot-id/{game_name}/{tag_line}",
        )
        puuid = acct["puuid"]
        ids = await riot_get(
            client,
            f"https://{cluster}.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids?queue=420&start=0&count={count}",
        )
        games = []
        for mid in ids:
            m = await riot_get(client, f"https://{cluster}.api.riotgames.com/lol/match/v5/matches/{mid}")
            info = m["info"]
            p = next(x for x in info["participants"] if x["puuid"] == puuid)
            ch = p.get("challenges", {})
            games.append({
                "win": 1 if p["win"] else 0,
                "durSec": info["gameDuration"],
                "k": p["kills"], "d": p["deaths"], "a": p["assists"],
                "kp": round(ch.get("killParticipation", 0) * 100),
                "dmgDealt": p["totalDamageDealtToChampions"],
                "dmgTaken": p["totalDamageTaken"],
                "gold": p["goldEarned"],
                "cs": p["totalMinionsKilled"] + p["neutralMinionsKilled"],
                "visionScore": p["visionScore"],
                "ctrlWards": p.get("visionWardsBoughtInGame", 0),
                "wardsPlaced": p.get("wardsPlaced", 0),
                "wardsKilled": p.get("wardsKilled", 0),
                "champ": p["championName"],
            })
            await asyncio.sleep(0.06)  # レート制限対策
        return games


LABELS = {
    "k": "キル", "d": "デス", "a": "アシスト", "kp": "キル関与率",
    "csMin": "分間CS", "dmgMin": "与ダメージ/分", "dmgTakenMin": "被ダメージ/分",
    "goldMin": "ゴールド/分", "visionMin": "視界スコア/分",
    "ctrlWards": "コントロールワード", "wardsPlaced": "ワード設置数",
    "wardsKilled": "ワード破壊数", "durMin": "試合時間(分)",
}


def analyze(games: list) -> dict:
    df = pd.DataFrame(games)
    df = df[df.durSec >= 300].copy()  # リメイク除外
    df["win"] = df.win.astype(int)
    if len(df) < 20:
        raise HTTPException(400, f"分析には最低20試合必要です(現在 {len(df)} 試合)。")
    df["durMin"] = df.durSec / 60
    df["csMin"] = (df.cs / df.durMin).round(2)
    df["dmgMin"] = df.dmgDealt / df.durMin
    df["dmgTakenMin"] = df.dmgTaken / df.durMin
    if "gold" in df.columns and (df.gold > 0).all():
        df["goldMin"] = df.gold / df.durMin
    if "visionScore" in df.columns:
        df["visionMin"] = df.visionScore / df.durMin

    feats = [f for f in ["k", "d", "a", "kp", "csMin", "dmgMin", "dmgTakenMin",
                         "goldMin", "visionMin", "ctrlWards", "wardsPlaced",
                         "wardsKilled", "durMin"] if f in df.columns]
    feats = [f for f in feats if df[f].std() > 0]

    X = df[feats]
    Xz = sm.add_constant((X - X.mean()) / X.std())
    model = sm.OLS(df.win, Xz).fit(cov_type="HC1")
    raw = sm.OLS(df.win, sm.add_constant(X)).fit(cov_type="HC1")

    coefs = [
        {"stat": f, "label": LABELS.get(f, f),
         "coef": round(float(model.params[f]), 4),
         "p": round(float(model.pvalues[f]), 4),
         "rawCoef": round(float(raw.params[f]), 5),
         "corr": round(float(df[f].corr(df.win)), 3)}
        for f in feats
    ]
    coefs.sort(key=lambda c: -c["coef"])

    death_buckets = []
    for lo, hi, label in [(0, 3, "0〜3"), (4, 6, "4〜6"), (7, 9, "7〜9"), (10, 99, "10以上")]:
        sub = df[(df.d >= lo) & (df.d <= hi)]
        if len(sub):
            death_buckets.append({"bucket": label, "winRate": round(sub.win.mean() * 100, 1), "games": len(sub)})

    champs = (df.groupby("champ")["win"].agg(["count", "mean"]).reset_index()
              .query("count >= 3").sort_values("mean", ascending=False))
    champ_table = [{"champ": r["champ"], "games": int(r["count"]), "winRate": round(r["mean"] * 100, 1)}
                   for _, r in champs.iterrows()]

    sig = [c for c in coefs if c["p"] < 0.05]
    top_pos = [c for c in sig if c["coef"] > 0][:3]
    top_neg = sorted([c for c in sig if c["coef"] < 0], key=lambda c: c["coef"])[:3]
    advice = build_advice(df, coefs)

    return {
        "n": len(df),
        "wins": int(df.win.sum()),
        "winRate": round(df.win.mean() * 100, 1),
        "r2": round(float(model.rsquared), 3),
        "coefs": coefs,
        "topPositive": top_pos,
        "topNegative": top_neg,
        "deathBuckets": death_buckets,
        "champs": champ_table,
        "advice": advice,
        "avgWin": df[df.win == 1][["k", "d", "a", "csMin"]].mean().round(2).to_dict(),
        "avgLoss": df[df.win == 0][["k", "d", "a", "csMin"]].mean().round(2).to_dict(),
    }


def build_advice(df, coefs) -> list:
    """ルールベースの改善アドバイス生成(AI不使用)"""
    adv = []
    c = {x["stat"]: x for x in coefs}

    d = c.get("d")
    if d and d["p"] < 0.05 and d["coef"] < 0:
        pp = abs(round(d["rawCoef"] * 100, 1))
        low = df[df.d <= 6].win.mean() * 100
        high = df[df.d >= 7].win.mean() * 100 if len(df[df.d >= 7]) else None
        msg = f"デスを1減らすごとに勝率約{pp}ポイント上昇の計算。6デス以下の試合は勝率{low:.0f}%"
        if high is not None:
            msg += f"、7デス以上では{high:.0f}%"
        adv.append({"title": "デスを減らす(最優先)", "detail": msg + "。欲張った延命ファイトと単独行動を見直しましょう。"})

    a = c.get("a")
    if a and a["p"] < 0.05 and a["coef"] > 0:
        adv.append({"title": "生存してファイトに参加し続ける",
                    "detail": f"アシスト1つで勝率約{abs(round(a['rawCoef']*100,1))}ポイント上昇。デスを抑えつつ集団戦への参加率を上げるのが最も効率的です。"})

    cs = c.get("csMin")
    if cs and cs["p"] >= 0.05:
        adv.append({"title": "CSを追いすぎない",
                    "detail": "分間CSは勝敗と統計的に有意な関係がありません。危険なサイドレーンでのファーム継続はリスクに見合いません。"})
    elif cs and cs["p"] < 0.05 and cs["coef"] > 0:
        adv.append({"title": "レーニングを磨く",
                    "detail": f"分間CS+1で勝率約{abs(round(cs['rawCoef']*100,1))}ポイント上昇。15分までのCS精度を重点練習しましょう。"})

    v = c.get("visionMin")
    if v and v["p"] < 0.05 and v["coef"] > 0:
        adv.append({"title": "視界を制する",
                    "detail": "視界スコアが勝率に有意にプラス。リコールごとのコントロールワード購入を徹底しましょう。"})

    dur = c.get("durMin")
    if dur and dur["p"] < 0.05 and dur["coef"] < 0:
        adv.append({"title": "リードしたら試合を畳む",
                    "detail": "同条件なら試合が長引くほど負けに傾く傾向。有利な時間帯にオブジェクトで決着を付けに行きましょう。"})

    best = [x for x in df.groupby("champ")["win"].agg(["count", "mean"]).reset_index().to_dict("records") if x["count"] >= 5]
    if best:
        b = max(best, key=lambda x: x["mean"])
        w = min(best, key=lambda x: x["mean"])
        if b["mean"] - w["mean"] > 0.2:
            adv.append({"title": "チャンピオンプールを絞る",
                        "detail": f"{b['champ']}は{b['count']}戦勝率{b['mean']*100:.0f}%、一方{w['champ']}は{w['count']}戦{w['mean']*100:.0f}%。得意チャンピオンに集中するのが近道です。"})
    return adv


@app.get("/api/analyze")
async def api_analyze(
    riotId: str = Query("", description="ゲーム名#タグ 例: ok0gekeN#0603"),
    region: str = Query("jp1"),
    count: int = Query(50, ge=20, le=95),
    demo: bool = Query(False),
):
    if demo:
        demo_file = BASE_DIR / "demo_games.json"
        raw = json.loads(demo_file.read_text(encoding="utf-8"))
        result = analyze(raw)
        result["player"] = "デモデータ (ok0gekeN#0603 直近100試合)"
        return result

    if not RIOT_API_KEY:
        raise HTTPException(503, "サーバーにRIOT_API_KEYが設定されていません。デモモードをお試しください。")
    if "#" not in riotId:
        raise HTTPException(400, "Riot IDは「ゲーム名#タグ」の形式で入力してください。")
    game_name, tag_line = riotId.split("#", 1)

    key = (riotId.lower(), region, count)
    cached = cache_get(key)
    if cached:
        return cached

    games = await fetch_games(game_name.strip(), tag_line.strip(), region, count)
    result = analyze(games)
    result["player"] = riotId
    cache_set(key, result)
    return result


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
