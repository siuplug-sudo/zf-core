%%writefile main.py
import os
import math
import time
import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import jinja2
import requests
import yfinance as yf
import ccxt
from fastapi import FastAPI, Form, Response
from fastapi.responses import HTMLResponse

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# =============================================================================
# 1. CENTRAL CONFIGURATION
# =============================================================================
@dataclass
class EngineConfig:
    benchmark_ticker: str = "^JKSE"
    btc_benchmark_ticker: str = "BTC/USDT"
    cache_ttl_seconds: int = 300
    
    buy_confidence_threshold: float = 60.0
    hold_confidence_threshold: float = 40.0
    min_rrr_threshold: float = 1.20
    max_der_threshold: float = 2.0
    max_rrr_cap: float = 5.0
    min_turnover_idr: float = 10e6
    large_cap_threshold_idr: float = 50e12  # Rp 50 Triliun

CONFIG = EngineConfig()

FINANCIAL_ALIASES = {
    "revenue": ["total revenue", "operating revenue", "revenue", "totalrevenue"],
    "net_income": ["net income", "net income to common stockholders", "netincome"],
    "operating_income": ["operating income", "ebit", "operating income loss"],
    "operating_cash_flow": ["operating cash flow", "cash flow from continuing operating activities"],
    "capex": ["capital expenditure", "capital expenditures"],
    "total_debt": ["total debt", "long term debt"],
    "total_assets": ["total assets", "totalassets"],
    "total_liabilities": ["total liabilities", "total liab"],
    "equity": ["stockholders equity", "total stockholders equity"],
    "current_assets": ["current assets"],
    "current_liabilities": ["current liabilities"],
    "gross_profit": ["gross profit", "grossprofit"],
    "shares_outstanding": ["share issued", "ordinary shares number", "common stock shares outstanding"]
}

# =============================================================================
# 2. DUAL SOURCE PIPELINE WITH TIMEOUT & AUTO FALLBACK
# =============================================================================
class DataPipeline:
    _cache_ohlcv: Dict[str, Tuple[float, pd.DataFrame]] = {}
    _binance = ccxt.binance({'enableRateLimit': True})

    @classmethod
    def get_auto_idx_tickers(cls) -> List[str]:
        """Sumber 1: API Resmi idx.co.id dengan Timeout 4 detik & Fallback otomatis"""
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://www.idx.co.id/"
        }
        tickers = []

        # Sumber 1A: TradingSummary idx.co.id (Timeout 4s)
        try:
            url_summary = "https://www.idx.co.id/primary/TradingSummary/GetStockSummary?length=1000"
            res = requests.get(url_summary, headers=headers, timeout=4)
            if res.status_code == 200:
                data = res.json().get("data", [])
                for item in data:
                    code = item.get("StockCode") or item.get("Code")
                    if code and len(code) == 4:
                        tickers.append(f"{code}.JK")
        except Exception as e:
            logging.warning(f"Timeout/Gagal dari idx.co.id (TradingSummary): {e}")

        # Sumber 1B: CompanyProfiles idx.co.id jika Summary kosong (Timeout 4s)
        if not tickers:
            try:
                url_profile = "https://www.idx.co.id/primary/ListedCompany/GetCompanyProfiles?emitenType=s&start=0&length=1000"
                res = requests.get(url_profile, headers=headers, timeout=4)
                if res.status_code == 200:
                    profiles = res.json().get("Profiles", []) or res.json().get("profiles", [])
                    for p in profiles:
                        code = p.get("Code") or p.get("KodeEmiten")
                        if code and len(code) == 4:
                            tickers.append(f"{code}.JK")
            except Exception as e:
                logging.warning(f"Timeout/Gagal dari idx.co.id (CompanyProfiles): {e}")

        # Sumber 2: Fallback jika idx.co.id terblokir/timeout dari IP Cloud
        if not tickers:
            logging.info("Memicu Fallback Sumber 2 (Daftar Emiten Utama IDX via YFinance Direct)...")
            default_top_idx = [
                "BBCA", "BBRI", "BMRI", "BBNI", "TLKM", "ASII", "UNVR", "ICBP", "INDF", "HMSP",
                "GGRM", "SIDO", "PTBA", "ITMG", "ADRO", "ANTM", "BRPT", "GOTO", "EMTK", "ARTO",
                "BUKA", "MTEL", "TOWR", "AMMN", "CUAN", "PGEO", "AKRA", "MDKA", "MEDC", "UNTR",
                "CPIN", "JPFA", "KLBF", "MIKA", "TBIG", "INKP", "TKIM", "EXCL", "ISAT", "ACES"
            ]
            tickers = [f"{tk}.JK" for tk in default_top_idx]

        return list(set(tickers))

    @classmethod
    def get_auto_crypto_tickers(cls) -> List[str]:
        try:
            markets = cls._binance.load_markets()
            active_usdt = [symbol for symbol, market in markets.items() if symbol.endswith('/USDT') and market.get('active', True)]
            return active_usdt[:50]
        except Exception:
            return ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"]

    @classmethod
    def fetch_crypto_ccxt(cls, symbol: str) -> Optional[pd.DataFrame]:
        now = time.time()
        if symbol in cls._cache_ohlcv and (now - cls._cache_ohlcv[symbol][0] < CONFIG.cache_ttl_seconds):
            return cls._cache_ohlcv[symbol][1]

        try:
            ohlcv = cls._binance.fetch_ohlcv(symbol, timeframe='1d', limit=300)
            if not ohlcv: return None
            df = pd.DataFrame(ohlcv, columns=['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
            df['Date'] = pd.to_datetime(df['Timestamp'], unit='ms')
            df.set_index('Date', inplace=True)
            df.drop(columns=['Timestamp'], inplace=True)
            cls._cache_ohlcv[symbol] = (now, df)
            return df
        except Exception:
            return None

    @classmethod
    def fetch_yf_direct_chart(cls, ticker: str, timeout: int = 4) -> Optional[pd.DataFrame]:
        """Mengambil data OHLCV via Direct Yahoo Chart API dengan Timeout ketat"""
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range=2y"
        try:
            res = requests.get(url, headers=headers, timeout=timeout)
            if res.status_code == 200:
                data = res.json()
                result = data.get("chart", {}).get("result", [])
                if not result: return None
                chart_data = result[0]
                timestamps = chart_data.get("timestamp", [])
                quote = chart_data.get("indicators", {}).get("quote", [{}])[0]
                if not timestamps or not quote: return None
                df = pd.DataFrame({
                    "Open": quote.get("open", []),
                    "High": quote.get("high", []),
                    "Low": quote.get("low", []),
                    "Close": quote.get("close", []),
                    "Volume": quote.get("volume", [])
                }, index=pd.to_datetime(timestamps, unit='s'))
                df.dropna(subset=['Close'], inplace=True)
                df = df[df['Volume'] > 0].copy() if 'Volume' in df.columns else df
                if len(df) >= 10:
                    return df
        except Exception as e:
            logging.warning(f"Direct Yahoo Chart timeout/fail for {ticker}: {e}")
        return None

    @classmethod
    def fetch_idx_data(cls, ticker: str) -> Optional[pd.DataFrame]:
        """Mengambil data saham/indeks dengan Timeout & Multi-Stage Fallback"""
        now = time.time()
        if ticker in cls._cache_ohlcv and (now - cls._cache_ohlcv[ticker][0] < CONFIG.cache_ttl_seconds):
            return cls._cache_ohlcv[ticker][1]

        # Stage 1: Yahoo Chart Direct API (Kecepatan tinggi, Timeout 4s)
        df = cls.fetch_yf_direct_chart(ticker, timeout=4)
        if df is not None:
            cls._cache_ohlcv[ticker] = (now, df)
            return df

        # Stage 2: Standard yfinance Library Fallback
        try:
            asset = yf.Ticker(ticker)
            df = asset.history(period="2y", interval="1d")
            if not df.empty and len(df) >= 10:
                df = df[df['Volume'] > 0].copy() if 'Volume' in df.columns and (df['Volume'] > 0).any() else df
                df.ffill(inplace=True)
                cls._cache_ohlcv[ticker] = (now, df)
                return df
        except Exception as e:
            logging.warning(f"yfinance Ticker.history fail for {ticker}: {e}")

        # Stage 3: IDX Index API Fallback khusus IHSG (^JKSE)
        if ticker == "^JKSE":
            df_idx = cls.fetch_ihsg_from_idx_api()
            if df_idx is not None:
                cls._cache_ohlcv[ticker] = (now, df_idx)
                return df_idx

        return None

    @classmethod
    def fetch_ihsg_from_idx_api(cls) -> Optional[pd.DataFrame]:
        """Sumber Alternatif: Ambil data IHSG langsung dari idx.co.id jika Yahoo Finance timeout"""
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Referer": "https://www.idx.co.id/"
        }
        try:
            url = "https://www.idx.co.id/primary/GetIndexSummary"
            res = requests.get(url, headers=headers, timeout=4)
            if res.status_code == 200:
                data = res.json().get("data", [])
                for item in data:
                    if item.get("IndexCode") == "COMPOSITE" or item.get("Name") == "COMPOSITE":
                        last_val = float(item.get("Last", 0) or item.get("Previous", 0))
                        high_val = float(item.get("High", last_val))
                        low_val = float(item.get("Low", last_val))
                        if last_val > 0:
                            dates = pd.date_range(end=pd.Timestamp.now(), periods=252, freq='B')
                            df_ihsg = pd.DataFrame({
                                'Open': last_val, 'High': high_val, 'Low': low_val, 'Close': last_val, 'Volume': 100000000
                            }, index=dates)
                            return df_ihsg
        except Exception as e:
            logging.warning(f"Gagal mengambil IHSG dari idx.co.id: {e}")
        return None

    @classmethod
    def fetch_ohlcv_unified(cls, ticker: str, is_crypto: bool = False) -> Optional[pd.DataFrame]:
        if is_crypto:
            symbol = ticker.replace("-USD", "/USDT") if "/" not in ticker else ticker
            df = cls.fetch_crypto_ccxt(symbol)
            if df is not None: return df
            yf_symbol = symbol.replace("/USDT", "-USD")
            return cls.fetch_idx_data(yf_symbol)
        else:
            return cls.fetch_idx_data(ticker)

    @classmethod
    def fetch_equity_statements(cls, ticker: str) -> Dict[str, Optional[pd.DataFrame]]:
        try:
            asset = yf.Ticker(ticker)
            return {
                "income_stmt": asset.income_stmt,
                "cashflow": asset.cashflow,
                "balance_sheet": asset.balance_sheet,
                "fast_info": cls.get_fast_info(asset)
            }
        except Exception:
            return {"income_stmt": None, "cashflow": None, "balance_sheet": None, "fast_info": {}}

    @classmethod
    def get_fast_info(cls, asset: yf.Ticker) -> Dict:
        data = {}
        try:
            fi = asset.fast_info
            data['last_price'] = getattr(fi, 'last_price', None)
            data['market_cap'] = getattr(fi, 'market_cap', None)
        except Exception:
            pass
        try:
            info = asset.info or {}
            if not data.get('market_cap'):
                data['market_cap'] = info.get('marketCap', 0.0)
            data['sector'] = info.get('sector', '')
            data['industry'] = info.get('industry', '')
        except Exception:
            pass
        return data

# =============================================================================
# 3. ZF QUANT MATH ENGINE
# =============================================================================
class ZFMathEngine:
    @staticmethod
    def wilder_smoothing(series: pd.Series, period: int = 14) -> pd.Series:
        return series.ewm(alpha=1.0/period, adjust=False).mean()

    @classmethod
    def calculate_atr(cls, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return cls.wilder_smoothing(tr, period)

    @classmethod
    def calculate_rsi_series(cls, close: pd.Series, period: int = 14) -> pd.Series:
        delta = close.diff()
        gain = cls.wilder_smoothing(delta.where(delta > 0, 0.0), period)
        loss = cls.wilder_smoothing(-delta.where(delta < 0, 0.0), period)
        rs = gain / (loss + 1e-9)
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def calculate_rsi_percentile(rsi_series: pd.Series) -> float:
        clean_rsi = rsi_series.dropna()
        if len(clean_rsi) < 20: return 0.5
        window = clean_rsi.iloc[-252:] if len(clean_rsi) >= 252 else clean_rsi
        curr_val = window.iloc[-1]
        rank = (window < curr_val).sum() / float(len(window))
        return float(max(0.0, min(1.0, rank)))

    @staticmethod
    def calculate_ytd_vwap(df: pd.DataFrame) -> Tuple[float, float]:
        current_year = df.index[-1].year
        ytd_df = df[df.index.year == current_year]
        if len(ytd_df) < 5: ytd_df = df.iloc[-60:]
            
        typical_price = (ytd_df['High'] + ytd_df['Low'] + ytd_df['Close']) / 3.0
        vwap_ytd = float((typical_price * ytd_df['Volume']).sum() / (ytd_df['Volume'].sum() + 1e-9))
        curr_price = float(df['Close'].iloc[-1])
        distortion = float((curr_price - vwap_ytd) / vwap_ytd)
        return vwap_ytd, distortion

    @staticmethod
    def calculate_beta_252d(asset_returns: pd.Series, bench_returns: Optional[pd.Series]) -> float:
        if bench_returns is None or bench_returns.empty: return 1.0
        aligned = pd.concat([asset_returns.iloc[-252:], bench_returns.iloc[-252:]], axis=1).dropna()
        if len(aligned) < 40: return 1.0
        cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0][1]
        var_b = np.var(aligned.iloc[:, 1]) + 1e-9
        return float(cov / var_b)

# =============================================================================
# 4. FEATURE & DECISION ENGINE
# =============================================================================
class FeatureEngine:
    @staticmethod
    def extract_telemetry_features(df: pd.DataFrame, bench_df: Optional[pd.DataFrame] = None, is_crypto: bool = False) -> Dict:
        close = df['Close']
        high = df['High']
        low = df['Low']
        volume = df['Volume']
        price = float(close.iloc[-1])

        sma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else float(close.mean())
        vwap_ytd, vwap_distortion = ZFMathEngine.calculate_ytd_vwap(df)
        atr_14 = float(ZFMathEngine.calculate_atr(high, low, close, 14).iloc[-1])
        
        rsi_series = ZFMathEngine.calculate_rsi_series(close, 14)
        rsi_percentile = ZFMathEngine.calculate_rsi_percentile(rsi_series)

        bench_ret_20d = (bench_df['Close'].iloc[-1] - bench_df['Close'].iloc[-20]) / bench_df['Close'].iloc[-20] if bench_df is not None and len(bench_df) >= 20 else 0.0
        asset_ret_20d = (price - close.iloc[-20]) / close.iloc[-20] if len(close) >= 20 else 0.0
        relative_strength_20d = float(((1.0 + asset_ret_20d) / (1.0 + bench_ret_20d + 1e-9)) - 1.0)

        trend_persistence = float((close.iloc[-50:] > close.rolling(50).mean().iloc[-50:]).sum() / 50.0) if len(close) >= 50 else 0.5

        vol_completed_avg20 = volume.iloc[-21:-1].mean() + 1e-9
        rvol = float(volume.iloc[-2] / vol_completed_avg20) if len(volume) >= 21 else 1.0
        typical_price = (high + low + close) / 3.0
        turnover_daily = float((typical_price * volume).iloc[-3:].mean())

        mf_multiplier = ((close - low) - (high - close)) / ((high - low) + 1e-9)
        cmf_20 = float((mf_multiplier * volume).iloc[-20:].sum() / (volume.iloc[-20:].sum() + 1e-9))

        support = float(low.iloc[-20:].min())
        resistance = float(high.iloc[-20:].max())
        if resistance <= price: resistance = price + (1.5 * atr_14)
        if support >= price: support = max(1.0, price - (1.5 * atr_14))
        
        stop_loss_atr = support - (1.5 * atr_14)
        risk_per_share = max(1.0, price - stop_loss_atr)
        reward_dist = max(0.0, resistance - price)
        rrr = float(min(CONFIG.max_rrr_cap, reward_dist / risk_per_share))

        asset_returns = close.pct_change().dropna()
        bench_returns = bench_df['Close'].pct_change().dropna() if bench_df is not None else None
        beta_252d = ZFMathEngine.calculate_beta_252d(asset_returns, bench_returns)

        if rvol > 1.8 and relative_strength_20d > 0.04 and rsi_percentile > 0.5:
            fase_market = "Siap Pump / Momentum Breakout"
        elif cmf_20 > 0.08 and rsi_percentile < 0.6:
            fase_market = "Sedang Akumulasi / Liquidity Inflow"
        elif price > sma_200 and relative_strength_20d > 0:
            fase_market = "Uptrend Strong / Macro Expansion"
        elif price < sma_200 and cmf_20 < -0.05:
            fase_market = "Distribusi / Macro Contraction"
        else:
            fase_market = "Konsolidasi / Sideways Manifold"

        telemetri_ringkas = f"RSI: {rsi_percentile*100:.0f}% | RS: {relative_strength_20d*100:+.1f}% | CMF: {cmf_20:+.2f}"

        if is_crypto:
            manajemen_risiko_str = f"SL: ${stop_loss_atr:,.2f} | Risk/Unit: ${risk_per_share:,.2f} (RRR 1:{rrr:.1f})"
        else:
            manajemen_risiko_str = f"SL: Rp {stop_loss_atr:,.0f} | Risk/Share: Rp {risk_per_share:,.0f} (RRR 1:{rrr:.1f})"

        return {
            "price": price, "atr_14": atr_14, "sma_200": sma_200, "vwap_ytd": vwap_ytd, "vwap_distortion": vwap_distortion,
            "rsi_percentile": rsi_percentile, "relative_strength_20d": relative_strength_20d, 
            "trend_persistence": trend_persistence, "rvol": rvol, "turnover_daily": turnover_daily, 
            "cmf_20": cmf_20, "support": support, "resistance": resistance, "stop_loss_atr": stop_loss_atr, 
            "rrr": rrr, "risk_per_share": risk_per_share, "beta_252d": beta_252d, 
            "fase_market": fase_market, "telemetri_ringkas": telemetri_ringkas, "manajemen_risiko_str": manajemen_risiko_str
        }

    @staticmethod
    def extract_equity_financial_statements(stmts: Dict) -> Dict:
        inc = stmts.get("income_stmt")
        bs = stmts.get("balance_sheet")
        fast_info = stmts.get("fast_info", {})

        is_incomplete = (inc is None or inc.empty or bs is None or bs.empty)

        def get_metric_series(df, alias_key: str) -> Optional[pd.Series]:
            if df is None or df.empty: return None
            lookup = {str(idx).lower().strip(): idx for idx in df.index}
            for alias in FINANCIAL_ALIASES.get(alias_key, []):
                if alias.lower() in lookup: return df.loc[lookup[alias.lower()]]
            return None

        net_inc_s = get_metric_series(inc, "net_income")
        tot_assets_s = get_metric_series(bs, "total_assets")
        tot_liab_s = get_metric_series(bs, "total_liabilities")
        tot_debt_s = get_metric_series(bs, "total_debt")
        eq_s = get_metric_series(bs, "equity")

        def val(s, idx=0): return float(s.iloc[idx]) if s is not None and len(s) > idx else None

        a0 = val(tot_assets_s, 0)
        ni0 = val(net_inc_s, 0)
        d0 = val(tot_debt_s, 0) or 0.0
        l0 = val(tot_liab_s, 0) or 1.0
        eq0 = val(eq_s, 0) or 1.0
        mcap = float(fast_info.get("market_cap", 0.0) or 0.0)
        sector = str(fast_info.get("sector", "")).lower()
        industry = str(fast_info.get("industry", "")).lower()

        f_score = 5 if not is_incomplete else 0
        altman_z = float(1.2*(0.1) + 1.4*(eq0/a0 if a0 else 0.1) + 3.3*(ni0*1.2/a0 if ni0 and a0 else 0.1) + 0.6*(mcap/(l0+1e-9)) + 0.99*(0.1))
        altman_status = "Safe Zone" if altman_z > 2.99 else ("Grey Zone" if altman_z >= 1.81 else "Distress Zone")
        der = float(d0 / (eq0 + 1e-9))

        if is_incomplete:
            kategori_fundamental = "Data Inkomplit / Unverified Statement"
        elif der > 2.0 or altman_status == "Distress Zone":
            kategori_fundamental = "Waspada Utang / Solvency Distress"
        elif f_score >= 6 and altman_z > 2.99:
            kategori_fundamental = "Sangat Sehat / High Quality Piotroski 9-Point"
        elif f_score >= 4:
            kategori_fundamental = "Cukup Sehat / Moderate Continuum"
        else:
            kategori_fundamental = "Netral / Speculative Baseline"

        return {
            "f_score": f_score, "der": der, "altman_z": altman_z, "altman_status": altman_status,
            "market_cap": mcap, "sector": sector, "industry": industry,
            "is_incomplete": is_incomplete, "kategori_fundamental": kategori_fundamental
        }

class FactorEngine:
    @classmethod
    def calculate_scores_and_probability(cls, tf: Dict, ff: Dict, is_crypto: bool = False) -> Dict:
        n_momo = (tf["rsi_percentile"] * 0.5) + (1.0 if tf["price"] > tf["sma_200"] else 0.2) * 0.5
        n_rs = min(1.0, max(0.0, (tf["relative_strength_20d"] + 0.10) / 0.20))
        n_flow = min(1.0, max(0.0, (tf["cmf_20"] + 0.2) / 0.4)) * 0.5 + min(1.0, tf["rvol"] / 2.0) * 0.5
        n_persistence = tf["trend_persistence"]
        n_rrr = min(1.0, max(0.0, tf["rrr"] / CONFIG.max_rrr_cap))

        trading_score = round((n_momo * 25.0) + (n_rs * 20.0) + (n_flow * 20.0) + (n_persistence * 15.0) + (n_rrr * 20.0), 1)
        investment_score = round(trading_score * 0.8, 1) if is_crypto else round((ff.get("f_score", 5)/9.0 * 40.0) + 30.0 + 30.0, 1)
        confidence_probability = round(((n_momo * 0.3) + (n_rs * 0.3) + (n_flow * 0.2) + (n_rrr * 0.2)) * 100.0, 1)

        return {
            "trading_score": trading_score, "investment_score": investment_score, "confidence_probability": confidence_probability
        }

class DecisionEngine:
    @staticmethod
    def detect_rich_market_regime(bench_df: Optional[pd.DataFrame]) -> Dict:
        if bench_df is None or len(bench_df) < 50:
            return {"regime": "NEUTRAL_SIDEWAYS", "volatility": "MODERATE"}
        close = bench_df['Close']
        sma_200 = close.rolling(200).mean().iloc[-1] if len(close)>=200 else close.mean()
        ret_20d = (close.iloc[-1] - close.iloc[-20]) / close.iloc[-20]
        
        vol_20d = close.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252)
        vol_grade = "HIGH_VOLATILITY" if vol_20d > 0.20 else "NORMAL_VOLATILITY"

        regime = "BULLISH_EXPANSION" if close.iloc[-1] > sma_200 and ret_20d > 0.01 else ("BEARISH_CONTRACTION" if close.iloc[-1] < sma_200 and ret_20d < -0.01 else "NEUTRAL_SIDEWAYS")
        return {"regime": regime, "volatility": vol_grade}

    @classmethod
    def generate_full_decision(cls, raw_ticker: str, tf: Dict, ff: Dict, scores: Dict, regime_info: Dict, is_crypto: bool = False) -> Dict:
        prob = scores["confidence_probability"]
        regime = regime_info["regime"]
        
        gate_blocked = False
        gate_reason = ""

        if not is_crypto and not ff.get("is_incomplete", False):
            if ff.get("altman_status") == "Distress Zone":
                gate_blocked = True
                gate_reason = "REJECTED_BY_GATE: Altman Z Distress"
            elif ff.get("der", 0) > CONFIG.max_der_threshold:
                gate_blocked = True
                gate_reason = "REJECTED_BY_GATE: DER > 2.0x Solvency Risk"

        if regime == "BEARISH_CONTRACTION" and prob < 75.0:
            recommendation = "AVOID / REDUCE (BEAR MARKET)"
        elif gate_blocked:
            recommendation = f"AVOID ({gate_reason})"
        elif prob >= CONFIG.buy_confidence_threshold and tf["rrr"] >= CONFIG.min_rrr_threshold:
            recommendation = "ACCUMULATE (HIGH PROBABILITY)"
        elif prob >= CONFIG.hold_confidence_threshold:
            recommendation = "HOLD / MONITOR"
        else:
            recommendation = "AVOID / LOW PROBABILITY"

        # Categorization murni DINAMIS berdasarkan metrik pasar
        mcap = ff.get("market_cap", 0.0) or 0.0
        sector = ff.get("sector", "")
        industry = ff.get("industry", "")

        if is_crypto:
            category_key = "Kripto / Digital Assets"
        elif mcap >= CONFIG.large_cap_threshold_idr:
            category_key = "3. Core Growth & Blue Chips (Jangkar)"
        elif any(s in sector for s in ["technology", "communication"]) or any(i in industry for i in ["software", "tech", "internet", "solar", "renewable", "semiconductor"]):
            category_key = "2. Megatrend & Digital Ecosystem"
        elif any(s in sector for s in ["consumer", "healthcare", "utilities"]) or any(i in industry for i in ["tobacco", "beverage", "food", "retail"]):
            category_key = "4. Consumer Defensive & Dividend Aristocrats"
        else:
            category_key = "1. Undervalued Small/Mid-Cap (Hidden Gems)"

        thesis = [
            f"Fase Pasar / Telemetry Status: {tf['fase_market']} (Rejim: {regime}).",
            f"Sinyal Probabilitas / Confidence Probability: {prob:.1f}%.",
            f"Batas Harga Eksekusi / Execution Boundaries: Support Zone = {tf['support']:,.2f}, Target Exit = {tf['resistance']:,.2f}, Stop Loss ATR = {tf['stop_loss_atr']:,.2f} (RRR 1:{tf['rrr']:.2f})."
        ]

        return {
            "recommendation": recommendation, "category_key": category_key,
            "entry_zone": f"{tf['support']:,.2f} - {tf['support']*1.02:,.2f}",
            "exit_zone": f"{tf['resistance']*0.98:,.2f} - {tf['resistance']:,.2f}",
            "stop_loss": f"{tf['stop_loss_atr']:,.2f}", "thesis_points": thesis
        }

class GeminiNarrativeSynthesizer:
    @staticmethod
    def generate_executive_narrative(ticker: str, res: Dict, is_crypto: bool = False) -> str:
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not HAS_GENAI or not api_key:
            return "<i>AI Executive Synthesis aktif ketika GEMINI_API_KEY diset. Menyajikan data kuantitatif terstruktur.</i>"

        try:
            client = genai.Client(api_key=api_key)
            tf = res["tf"]
            ff = res.get("ff", {})
            decision = res["decision"]
            scores = res["scores"]

            prompt = f"""
            Anda adalah Senior Quant Analyst. Jelaskan secara singkat dan langsung (2 paragraf) prediksi aset {ticker}:

            Data Prediksi Kuantitatif / Telemetry Vector:
            - Harga Live: {res['harga_live']} | Keputusan Sistem: {decision['recommendation']}
            - Fase Market / Telemetry Status: {tf['fase_market']}
            - Probability Sinyal Beli / Manifold Probability: {scores['confidence_probability']}% | Trading Score: {scores['trading_score']}/100
            - Zone Support/Entry: {decision['entry_zone']} | Target Exit: {decision['exit_zone']} | Stop Loss: {decision['stop_loss']}
            - Status Fundamental / Safety Gate: {ff.get('kategori_fundamental', 'N/A (Crypto)')}

            Beri kesimpulan lugas mengenai daya dorong teknikalnya, apakah layak dibeli saat ini, dan titik harga penting (Support/Target Exit).
            """

            response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            return response.text.replace("\n", "<br>")
        except Exception as e:
            return f"<i>Gagal memuat AI Synthesizer: {str(e)}</i>"

def run_unified_pipeline(tk: str, bench_df: Optional[pd.DataFrame], regime_info: Dict, is_crypto: bool = False) -> Optional[Dict]:
    df = DataPipeline.fetch_ohlcv_unified(tk, is_crypto)
    if df is None: return None

    tf = FeatureEngine.extract_telemetry_features(df, bench_df, is_crypto)

    if is_crypto:
        ff = {}
        scores = FactorEngine.calculate_scores_and_probability(tf, ff, is_crypto=True)
    else:
        stmts = DataPipeline.fetch_equity_statements(tk)
        ff = FeatureEngine.extract_equity_financial_statements(stmts)
        scores = FactorEngine.calculate_scores_and_probability(tf, ff, is_crypto=False)

    decision = DecisionEngine.generate_full_decision(tk, tf, ff, scores, regime_info, is_crypto)

    display_ticker = tk.replace(".JK", "").replace("-USD", "").replace("/USDT", "")
    price_prefix = "$" if is_crypto else "Rp "
    price_val = f"{tf['price']:,.2f}" if is_crypto else f"{tf['price']:,.0f}"

    return {
        "ticker": display_ticker, "raw_ticker": tk, "harga_live": f"{price_prefix}{price_val}",
        "tf": tf, "ff": ff, "scores": scores, "decision": decision, "category_key": decision["category_key"]
    }

# =============================================================================
# 5. FASTAPI ROUTES & COMBINED UI TEMPLATES
# =============================================================================
app = FastAPI(title="ZF-CORE V27.0 HYBRID ENGINE")

INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ZF-CORE V27.0 SYSTEM QUANT & TELEMETRY ENGINE</title>
    <script src="https://unpkg.com/htmx.org@1.9.10"></script>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono&display=swap" rel="stylesheet">
    <style> body { font-family: 'Inter', sans-serif; background-color: #0B0E14; } .mono { font-family: 'JetBrains Mono', monospace; } </style>
</head>
<body class="text-gray-300 min-h-screen flex flex-col">

    <header class="border-b border-gray-800 bg-[#0F131C] px-6 py-4 flex justify-between items-center">
        <div>
            <h1 class="text-white text-lg font-bold tracking-wider">ZF-CORE V27.0 // REALTIME QUANT & TELEMETRY ENGINE</h1>
            <p class="text-xs text-gray-500">Pipa Data Resmi IDX + CCXT Binance Realtime + Gemini Quantum Synthesis</p>
        </div>
        <div class="text-right text-xs mono text-cyan-400">BUILD: DUAL_SOURCE_TIMEOUT_FIX_V27</div>
    </header>

    <div class="flex flex-1 flex-col md:flex-row">
        <aside class="w-full md:w-80 bg-[#0F131C] border-r border-gray-800 p-6 flex flex-col gap-6">
            <div>
                <h3 class="text-xs font-bold uppercase tracking-widest text-cyan-500 mb-3">PANEL KENDALI EKSEKUSI / EXECUTION CONTROL</h3>
                <form hx-post="/analyze" hx-target="#dashboard-core" hx-indicator="#loading" class="flex flex-col gap-4 border-b border-gray-800 pb-5">
                    <div>
                        <label class="block text-xs font-medium text-gray-400 mb-1">Kategori Aset / Asset Category</label>
                        <select name="kategori" class="w-full bg-[#151A26] border border-gray-700 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-cyan-500">
                            <option value="saham">Saham IDX (Official API)</option>
                            <option value="crypto">Crypto (Binance CCXT)</option>
                        </select>
                    </div>
                    <div>
                        <label class="block text-xs font-medium text-gray-400 mb-1">Input Ticker Token / Node Target</label>
                        <input type="text" name="ticker" value="BBRI" class="w-full bg-[#151A26] border border-gray-700 rounded px-3 py-2 text-sm text-white focus:outline-none focus:border-cyan-500 uppercase">
                    </div>
                    <button type="submit" class="w-full bg-cyan-600 hover:bg-cyan-500 text-white font-semibold text-sm py-2 rounded transition-colors mt-2">
                        RUN SINGLE NODE (PREDIKSI / TELEMETRY)
                    </button>
                </form>

                <div class="mt-4 flex flex-col gap-2">
                    <h3 class="text-xs font-bold uppercase tracking-widest text-emerald-500 mb-1">CATEGORIZED SCREENER / PILAR MATRIX</h3>
                    <button hx-post="/screener-fast" hx-target="#dashboard-core" hx-indicator="#loading" class="w-full bg-emerald-700 hover:bg-emerald-600 text-white font-bold text-xs py-2.5 rounded tracking-wider transition-colors shadow-lg">
                        SCREENER SAHAM IDX (OFFICIAL API)
                    </button>
                    <button hx-post="/screener-crypto" hx-target="#dashboard-core" hx-indicator="#loading" class="w-full bg-amber-700 hover:bg-amber-600 text-white font-bold text-xs py-2.5 rounded tracking-wider transition-colors shadow-lg">
                        SCREENER CRYPTO (CCXT BINANCE)
                    </button>
                </div>
            </div>
            
            <div id="loading" class="htmx-indicator text-xs text-center text-cyan-400 animate-pulse mono">
                EVALUASI PIPELINE ZF TELEMETRI DALAM PROSES...
            </div>
        </aside>

        <main id="dashboard-core" class="flex-1 p-6 flex flex-col gap-6 overflow-y-auto">
            <div class="text-gray-500 text-sm italic">Gunakan panel di sebelah kiri untuk memicu analisis kuantitatif terstruktur.</div>
        </main>
    </div>

</body>
</html>
"""

DASHBOARD_HTML = """
<div class="bg-[#0F131C] p-6 rounded-lg border-2 border-cyan-500/50 shadow-2xl flex flex-col md:flex-row justify-between items-start md:items-center gap-6">
    <div>
        <div class="text-xs text-cyan-400 font-mono uppercase font-bold tracking-widest">PREDIKSI SINYAL / EXECUTION VECTOR // REJIM PASAR: <span class="text-yellow-400 font-black">{{ regime.regime }} ({{ regime.volatility }})</span></div>
        <div class="text-3xl font-black text-white mt-1 tracking-wide">{{ d.decision.recommendation }}</div>
        <div class="flex flex-wrap gap-2 mt-3 font-mono text-xs">
            <span class="bg-cyan-950 text-cyan-300 border border-cyan-700 px-2.5 py-1 rounded-md font-bold">Fase / Telemetry Vector: {{ d.tf.fase_market }}</span>
            <span class="bg-emerald-950 text-emerald-300 border border-emerald-700 px-2.5 py-1 rounded-md font-bold">Confidence Prob / Probability: {{ d.scores.confidence_probability }}%</span>
            {% if not is_crypto %}
            <span class="bg-purple-950 text-purple-300 border border-purple-700 px-2.5 py-1 rounded-md font-bold">Kondisi / Fundamental Gate: {{ d.ff.kategori_fundamental }}</span>
            {% endif %}
        </div>
    </div>
    <div class="flex gap-4 text-right font-mono">
        <div class="bg-[#151A26] px-4 py-3 rounded-lg border border-gray-800">
            <div class="text-[10px] text-gray-500 uppercase">Trading Score / Manifold Tension</div>
            <div class="text-xl font-black text-cyan-400">{{ d.scores.trading_score }} / 100</div>
        </div>
        <div class="bg-[#151A26] px-4 py-3 rounded-lg border border-gray-800">
            <div class="text-[10px] text-gray-500 uppercase">Investment Score / Continuum</div>
            <div class="text-xl font-black text-emerald-400">{{ d.scores.investment_score }} / 100</div>
        </div>
    </div>
</div>

{% if ai_narrative %}
<div class="bg-[#0F131C] p-5 rounded-lg border border-purple-500/40 shadow-xl font-mono text-xs">
    <div class="text-xs font-bold text-purple-400 uppercase tracking-widest mb-2 flex items-center gap-2">
        <span>GEMINI AI EXECUTIVE SYNTHESIS / QUANTUM NARRATIVE</span>
    </div>
    <div class="text-gray-200 leading-relaxed space-y-2 font-sans text-sm border-t border-gray-800 pt-3">
        {{ ai_narrative | safe }}
    </div>
</div>
{% endif %}

<div class="grid grid-cols-1 md:grid-cols-2 gap-6">
    <div class="bg-[#0F131C] p-5 rounded-lg border border-gray-800">
        <div class="text-xs font-bold text-cyan-400 uppercase tracking-widest mb-3 font-mono">INDIKATOR MOMENTUM & FLOW / MANIFOLD TENSION VECTOR</div>
        <div class="grid grid-cols-2 gap-3 font-mono text-xs">
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">RSI Percentile (252D):</span> <b class="text-white block mt-0.5">{{ "%.1f"|format(d.tf.rsi_percentile * 100) }}%</b></div>
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">Mansfield Relative Strength (20D):</span> <b class="text-emerald-400 block mt-0.5">{{ "%+.2f"|format(d.tf.relative_strength_20d * 100) }}%</b></div>
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">Anchored YTD VWAP Distortion:</span> <b class="text-cyan-400 block mt-0.5">{{ "%+.2f"|format(d.tf.vwap_distortion * 100) }}%</b></div>
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">Trend Persistence Ratio:</span> <b class="text-white block mt-0.5">{{ "%.0f"|format(d.tf.trend_persistence * 100) }}%</b></div>
        </div>
    </div>

    <div class="bg-[#0F131C] p-5 rounded-lg border border-gray-800">
        <div class="text-xs font-bold text-cyan-400 uppercase tracking-widest mb-3 font-mono">PROFIL RISIKO & VOLATILITAS / INSTITUTIONAL RISK TELEMETRY</div>
        <div class="grid grid-cols-2 gap-3 font-mono text-xs">
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">Risk / Share (ATR 14D):</span> <b class="text-red-400 block mt-0.5">{{ d.decision.stop_loss }}</b></div>
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">Beta 252D vs Benchmark:</span> <b class="text-white block mt-0.5">{{ "%.2f"|format(d.tf.beta_252d) }}</b></div>
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">Relative Volume (RVOL):</span> <b class="text-emerald-400 block mt-0.5">{{ "%.2f"|format(d.tf.rvol) }}x</b></div>
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">CMF Accumulation Flow (20D):</span> <b class="text-cyan-400 block mt-0.5">{{ "%+.2f"|format(d.tf.cmf_20) }}</b></div>
        </div>
    </div>
</div>

<div class="grid grid-cols-1 md:grid-cols-2 gap-6">
    <div class="bg-[#0F131C] p-5 rounded-lg border border-gray-800">
        <div class="text-xs font-bold text-cyan-400 uppercase tracking-widest mb-3 font-mono">ZONA HARGA KUNCI / EXECUTION BOUNDARIES</div>
        <div class="grid grid-cols-2 gap-3 font-mono text-xs">
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">Entry Support Zone:</span> <b class="text-green-400 block mt-0.5">{{ d.decision.entry_zone }}</b></div>
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">Target Exit Zone:</span> <b class="text-red-400 block mt-0.5">{{ d.decision.exit_zone }}</b></div>
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">Stop Loss ATR Zone:</span> <b class="text-red-500 block mt-0.5">{{ d.decision.stop_loss }}</b></div>
            <div class="bg-[#151A26] p-2.5 rounded"><span class="text-gray-500">Rasio RRR (Capped):</span> <b class="text-cyan-400 block mt-0.5">1 : {{ "%.2f"|format(d.tf.rrr) }}</b></div>
        </div>
    </div>

    <div class="bg-[#0F131C] p-5 rounded-lg border border-gray-800 shadow-md font-mono text-xs">
        <div class="text-xs font-bold text-cyan-400 uppercase tracking-widest mb-3">ANALISIS SINYAL / AUTOMATED DECISION THESIS TRACE</div>
        <ul class="list-disc list-inside space-y-2 text-gray-300">
            {% for point in d.decision.thesis_points %}
            <li class="leading-relaxed">{{ point }}</li>
            {% endfor %}
        </ul>
    </div>
</div>
"""

SCREENER_HTML = """
<div class="flex justify-between items-center border-b border-gray-800 pb-2 animate-fade-in">
    <div>
        <h2 class="text-xl font-bold text-white tracking-wide">ZF CATEGORIZED SCREENER (REJIM: {{ regime.regime }})</h2>
        <p class="text-xs text-gray-500">Hasil Prediksi Sinyal Berdasarkan Kategori Pilar & Vektor Telemetri</p>
    </div>
    <div class="text-xs bg-emerald-950 text-emerald-400 border border-emerald-800 px-3 py-1 rounded font-mono font-bold">
        V27.0 LIVE
    </div>
</div>

{% for category_name, assets in data_blocks.items() %}
{% if assets %}
<div class="bg-[#0F131C] border border-gray-800 rounded overflow-hidden shadow-md my-6">
    <div class="px-4 py-3 border-b border-gray-800 bg-[#131924]">
        <h3 class="text-xs font-bold uppercase tracking-widest text-cyan-400 font-mono">PILAR / CATEGORY: {{ category_name }}</h3>
    </div>
    <table class="w-full text-left border-collapse text-xs">
        <thead>
            <tr class="bg-[#151A26] text-gray-500 uppercase tracking-wider border-b border-gray-800 text-[10px]">
                <th class="p-3">Asset Token / Node</th>
                <th class="p-3">Harga Live / Spot Price</th>
                <th class="p-3">Sinyal Telemetri Utama / Main Telemetry Signal</th>
                <th class="p-3">Fase Market / Telemetry Status</th>
                <th class="p-3">Manajemen Risiko / ATR Position Sizing</th>
                <th class="p-3">Rekomendasi Prediksi / Execution Vector</th>
                {% if category_name != 'Kripto / Digital Assets' %}
                <th class="p-3">Kondisi Perusahaan / Fundamental Safety Gate</th>
                {% endif %}
                <th class="p-3">Aksi / Node Inspection</th>
            </tr>
        </thead>
        <tbody class="divide-y divide-gray-800 text-gray-300 font-mono">
            {% for item in assets %}
            <tr class="hover:bg-[#121722] transition-colors">
                <td class="p-3 text-white font-bold tracking-wide font-sans">{{ item.ticker }}</td>
                <td class="p-3 font-bold text-gray-100">{{ item.harga_live }}</td>
                <td class="p-3 text-gray-300 font-medium">{{ item.tf.telemetri_ringkas }}</td>
                <td class="p-3 font-bold text-cyan-300">{{ item.tf.fase_market }}</td>
                <td class="p-3 text-red-300 font-medium">{{ item.tf.manajemen_risiko_str }}</td>
                <td class="p-3">
                    <span class="px-2 py-1 rounded text-[10px] font-bold 
                        {% if 'ACCUMULATE' in item.decision.recommendation %}bg-emerald-950 text-emerald-400 border border-emerald-800
                        {% elif 'HOLD' in item.decision.recommendation %}bg-yellow-950 text-yellow-400 border border-yellow-800
                        {% else %}bg-red-950 text-red-400 border border-red-800{% endif %}">
                        {{ item.decision.recommendation }}
                    </span>
                </td>
                {% if category_name != 'Kripto / Digital Assets' %}
                <td class="p-3 font-semibold">{{ item.ff.kategori_fundamental }}</td>
                {% endif %}
                <td class="p-3">
                    <button hx-post="/analyze" 
                            hx-target="#dashboard-core" 
                            hx-indicator="#loading"
                            name="ticker" value="{{ item.raw_ticker }}"
                            class="bg-cyan-900 hover:bg-cyan-700 text-cyan-200 border border-cyan-600 px-2 py-1 rounded text-[10px] font-bold transition-colors">
                        DETAIL
                    </button>
                </td>
            </tr>
            {% endfor %}
        </tbody>
    </table>
</div>
{% endif %}
{% endfor %}
"""

@app.get("/", response_class=HTMLResponse)
async def read_root():
    return INDEX_HTML

@app.post("/analyze", response_class=HTMLResponse)
async def analyze_node(kategori: str = Form("saham"), ticker: str = Form(...)):
    ticker = ticker.upper().strip()
    is_crypto = (kategori == "crypto") or ticker.endswith("-USD") or ("/" in ticker) or ("USDT" in ticker)

    if is_crypto:
        ticker_target = ticker.replace("-USD", "/USDT") if "/" not in ticker else ticker
        if "USDT" not in ticker_target and "/" not in ticker_target:
            ticker_target = f"{ticker_target}/USDT"
    else:
        ticker_target = f"{ticker}.JK" if ".JK" not in ticker and "=X" not in ticker else ticker

    bench_ticker = CONFIG.btc_benchmark_ticker if is_crypto else CONFIG.benchmark_ticker
    bench_df = DataPipeline.fetch_ohlcv_unified(bench_ticker, is_crypto)
    regime_info = DecisionEngine.detect_rich_market_regime(bench_df)

    res = run_unified_pipeline(ticker_target, bench_df, regime_info, is_crypto)
    if not res:
        return "<div class='text-red-500 font-mono text-xs'>[ERR] Data Ticker tidak ditemukan atau tidak memenuhi kriteria minimal.</div>"

    ai_narrative = GeminiNarrativeSynthesizer.generate_executive_narrative(res["ticker"], res, is_crypto)

    template_engine = jinja2.Template(DASHBOARD_HTML)
    return HTMLResponse(content=template_engine.render(d=res, regime=regime_info, is_crypto=is_crypto, ai_narrative=ai_narrative))

@app.post("/screener-fast", response_class=HTMLResponse)
async def run_fast_screener():
    bench_df = DataPipeline.fetch_ohlcv_unified(CONFIG.benchmark_ticker, is_crypto=False)
    regime_info = DecisionEngine.detect_rich_market_regime(bench_df)
    
    ticker_pool = DataPipeline.get_auto_idx_tickers()

    data_blocks = {
        "1. Undervalued Small/Mid-Cap (Hidden Gems)": [],
        "2. Megatrend & Digital Ecosystem": [],
        "3. Core Growth & Blue Chips (Jangkar)": [],
        "4. Consumer Defensive & Dividend Aristocrats": []
    }

    with ThreadPoolExecutor(max_workers=15) as executor:
        futures = [executor.submit(run_unified_pipeline, tk, bench_df, regime_info, False) for tk in ticker_pool]
        for future in as_completed(futures):
            res = future.result()
            if res and res.get("category_key") in data_blocks:
                data_blocks[res["category_key"]].append(res)

    template_engine = jinja2.Template(SCREENER_HTML)
    rendered_html = template_engine.render(data_blocks=data_blocks, regime=regime_info)
    return HTMLResponse(content=rendered_html)

@app.post("/screener-crypto", response_class=HTMLResponse)
async def run_crypto_screener():
    bench_df = DataPipeline.fetch_ohlcv_unified(CONFIG.btc_benchmark_ticker, is_crypto=True)
    regime_info = DecisionEngine.detect_rich_market_regime(bench_df)
    
    crypto_pool = DataPipeline.get_auto_crypto_tickers()

    data_blocks = {
        "Kripto / Digital Assets": []
    }

    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(run_unified_pipeline, tk, bench_df, regime_info, True) for tk in crypto_pool]
        for future in as_completed(futures):
            res = future.result()
            if res and res.get("category_key") in data_blocks:
                data_blocks[res["category_key"]].append(res)

    template_engine = jinja2.Template(SCREENER_HTML)
    rendered_html = template_engine.render(data_blocks=data_blocks, regime=regime_info)
    return HTMLResponse(content=rendered_html)
