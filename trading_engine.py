"""
Improved Trading Engine with Error Handling
Specifically designed for MCX Natural Gas
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from scipy.stats import norm
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import ta
from config import Config
import warnings
warnings.filterwarnings('ignore')


class SignalType(Enum):
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    NEUTRAL = "NEUTRAL"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"


@dataclass
class OptionRecommendation:
    strike_price: float
    option_type: str  # CE or PE
    action: str  # BUY or SELL
    entry_price: float
    target_price: float
    stop_loss: float
    lot_size: int
    margin_required: float
    max_profit: float
    max_loss: float
    breakeven: float
    probability_of_profit: float


@dataclass
class TradeSignal:
    timestamp: datetime
    signal_type: SignalType
    current_price: float
    signal_strength: int
    trend: str
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: float
    target_3: float
    risk_reward: float
    indicators: Dict
    ce_recommendation: OptionRecommendation
    pe_recommendation: OptionRecommendation
    reasoning: List[str]


class ImprovedTechnicalAnalysis:
    """Advanced technical analysis with multiple confirmation signals"""
    
    @staticmethod
    def calculate_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3) -> pd.DataFrame:
        """Calculate Supertrend indicator - excellent for trend following"""
        try:
            hl2 = (df['high'] + df['low']) / 2
            
            # ATR
            atr = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=period).average_true_range()
            
            # Basic bands
            upper_band = hl2 + (multiplier * atr)
            lower_band = hl2 - (multiplier * atr)
            
            supertrend = pd.Series(index=df.index, dtype=float)
            direction = pd.Series(index=df.index, dtype=int)
            
            for i in range(period, len(df)):
                if df['close'].iloc[i] > upper_band.iloc[i-1]:
                    direction.iloc[i] = 1
                elif df['close'].iloc[i] < lower_band.iloc[i-1]:
                    direction.iloc[i] = -1
                else:
                    direction.iloc[i] = direction.iloc[i-1] if i > 0 else 1
                    
                if direction.iloc[i] == 1:
                    supertrend.iloc[i] = lower_band.iloc[i]
                else:
                    supertrend.iloc[i] = upper_band.iloc[i]
            
            df['supertrend'] = supertrend
            df['supertrend_direction'] = direction
        except Exception as e:
            print(f"Error calculating supertrend: {e}")
            df['supertrend'] = df['close']
            df['supertrend_direction'] = 1
        
        return df
    
    @staticmethod
    def calculate_vwap(df: pd.DataFrame) -> pd.Series:
        """Calculate VWAP"""
        try:
            typical_price = (df['high'] + df['low'] + df['close']) / 3
            vwap = (typical_price * df['volume']).cumsum() / df['volume'].cumsum()
            return vwap
        except:
            return df['close']
    
    @staticmethod
    def calculate_pivot_points(df: pd.DataFrame) -> Dict[str, float]:
        """Calculate daily pivot points"""
        try:
            high = df['high'].iloc[-1]
            low = df['low'].iloc[-1]
            close = df['close'].iloc[-1]
            
            pivot = (high + low + close) / 3
            
            r1 = 2 * pivot - low
            r2 = pivot + (high - low)
            r3 = high + 2 * (pivot - low)
            
            s1 = 2 * pivot - high
            s2 = pivot - (high - low)
            s3 = low - 2 * (high - pivot)
            
            return {
                'pivot': pivot,
                'r1': r1, 'r2': r2, 'r3': r3,
                's1': s1, 's2': s2, 's3': s3
            }
        except:
            return {
                'pivot': df['close'].iloc[-1],
                'r1': df['close'].iloc[-1] * 1.01,
                'r2': df['close'].iloc[-1] * 1.02,
                'r3': df['close'].iloc[-1] * 1.03,
                's1': df['close'].iloc[-1] * 0.99,
                's2': df['close'].iloc[-1] * 0.98,
                's3': df['close'].iloc[-1] * 0.97
            }
    
    @staticmethod
    def calculate_ichimoku(df: pd.DataFrame) -> pd.DataFrame:
        """Calculate Ichimoku Cloud"""
        try:
            # Tenkan-sen (Conversion Line)
            high_9 = df['high'].rolling(window=9).max()
            low_9 = df['low'].rolling(window=9).min()
            df['tenkan_sen'] = (high_9 + low_9) / 2
            
            # Kijun-sen (Base Line)
            high_26 = df['high'].rolling(window=26).max()
            low_26 = df['low'].rolling(window=26).min()
            df['kijun_sen'] = (high_26 + low_26) / 2
            
            # Senkou Span A (Leading Span A)
            df['senkou_span_a'] = ((df['tenkan_sen'] + df['kijun_sen']) / 2).shift(26)
            
            # Senkou Span B (Leading Span B)
            high_52 = df['high'].rolling(window=52).max()
            low_52 = df['low'].rolling(window=52).min()
            df['senkou_span_b'] = ((high_52 + low_52) / 2).shift(26)
        except Exception as e:
            print(f"Error calculating Ichimoku: {e}")
            df['tenkan_sen'] = df['close']
            df['kijun_sen'] = df['close']
            df['senkou_span_a'] = df['close']
            df['senkou_span_b'] = df['close']
        
        return df
    
    @staticmethod
    def detect_candlestick_patterns(df: pd.DataFrame) -> Dict[str, bool]:
        """Detect important candlestick patterns"""
        patterns = {}
        
        try:
            # Get last few candles
            c = df['close'].iloc[-1]
            o = df['open'].iloc[-1]
            h = df['high'].iloc[-1]
            l = df['low'].iloc[-1]
            
            c1 = df['close'].iloc[-2]
            o1 = df['open'].iloc[-2]
            h1 = df['high'].iloc[-2]
            l1 = df['low'].iloc[-2]
            
            body = abs(c - o)
            upper_shadow = h - max(c, o)
            lower_shadow = min(c, o) - l
            
            # Doji
            patterns['doji'] = body < (h - l) * 0.1
            
            # Hammer (bullish)
            patterns['hammer'] = (lower_shadow > body * 2) and (upper_shadow < body * 0.5) and (c > o)
            
            # Shooting Star (bearish)
            patterns['shooting_star'] = (upper_shadow > body * 2) and (lower_shadow < body * 0.5) and (c < o)
            
            # Bullish Engulfing
            patterns['bullish_engulfing'] = (c1 < o1) and (c > o) and (c > o1) and (o < c1)
            
            # Bearish Engulfing
            patterns['bearish_engulfing'] = (c1 > o1) and (c < o) and (c < o1) and (o > c1)
            
            # Morning Star (3 candle bullish)
            if len(df) >= 3:
                c2 = df['close'].iloc[-3]
                o2 = df['open'].iloc[-3]
                patterns['morning_star'] = (c2 < o2) and (abs(c1 - o1) < abs(c2 - o2) * 0.3) and (c > o) and (c > (o2 + c2) / 2)
            else:
                patterns['morning_star'] = False
                
        except Exception as e:
            print(f"Error detecting patterns: {e}")
            patterns = {
                'doji': False,
                'hammer': False,
                'shooting_star': False,
                'bullish_engulfing': False,
                'bearish_engulfing': False,
                'morning_star': False
            }
        
        return patterns


class OptionsCalculator:
    """Black-Scholes options calculator for Indian market with error handling"""
    
    @staticmethod
    def black_scholes(S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'CE') -> Dict:
        """
        Calculate option price and Greeks using Black-Scholes model with error handling
        
        S: Current price
        K: Strike price
        T: Time to expiry (in years)
        r: Risk-free rate
        sigma: Volatility (IV)
        option_type: 'CE' for Call, 'PE' for Put
        """
        try:
            # Input validation
            if S <= 0 or K <= 0:
                return {
                    'price': 0,
                    'delta': 0,
                    'gamma': 0,
                    'vega': 0,
                    'theta': 0,
                    'prob_itm': 0
                }
            
            if T <= 0:
                T = 1/365  # Minimum 1 day
                
            if sigma <= 0:
                sigma = 0.35  # Default volatility 35%
            
            # Calculate d1 and d2
            try:
                d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
                d2 = d1 - sigma * np.sqrt(T)
            except (ValueError, ZeroDivisionError):
                # Handle edge cases
                if S > K:
                    d1 = 10  # Deep ITM
                    d2 = 10
                else:
                    d1 = -10  # Deep OTM
                    d2 = -10
            
            # Calculate option price
            if option_type == 'CE':
                price = max(0, S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
                delta = norm.cdf(d1)
                prob_itm = norm.cdf(d2)
            else:  # PE
                price = max(0, K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))
                delta = norm.cdf(d1) - 1
                prob_itm = norm.cdf(-d2)
            
            # Greeks (with error handling)
            try:
                gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
            except:
                gamma = 0
                
            try:
                vega = S * norm.pdf(d1) * np.sqrt(T) / 100
            except:
                vega = 0
                
            try:
                if option_type == 'CE':
                    theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
                else:
                    theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
            except:
                theta = 0
            
            return {
                'price': round(max(0, price), 2),
                'delta': round(delta, 4),
                'gamma': round(gamma, 6),
                'vega': round(vega, 4),
                'theta': round(theta, 4),
                'prob_itm': round(prob_itm * 100, 2)
            }
            
        except Exception as e:
            print(f"Black-Scholes calculation error: {e}")
            return {
                'price': 0,
                'delta': 0,
                'gamma': 0,
                'vega': 0,
                'theta': 0,
                'prob_itm': 0
            }
    
    @staticmethod
    def get_strike_prices(current_price: float, num_strikes: int = 5) -> List[float]:
        """Get nearby strike prices based on MCX intervals"""
        try:
            interval = Config.MCX_NG_STRIKE_INTERVAL
            atm_strike = round(current_price / interval) * interval
            
            strikes = []
            for i in range(-num_strikes, num_strikes + 1):
                strike = atm_strike + (i * interval)
                if strike > 0:  # Only positive strikes
                    strikes.append(strike)
            
            return sorted(strikes)
        except:
            return [current_price * (0.9 + i * 0.02) for i in range(11)]
    
    @staticmethod
    def days_to_expiry() -> int:
        """Calculate days to next MCX expiry (25th of month)"""
        try:
            today = datetime.now()
            expiry_day = Config.EXPIRY_DAY
            
            # This month's expiry
            try:
                expiry_this_month = datetime(today.year, today.month, expiry_day)
            except ValueError:
                # If 25th doesn't exist (shouldn't happen), use last day
                import calendar
                last_day = calendar.monthrange(today.year, today.month)[1]
                expiry_this_month = datetime(today.year, today.month, min(expiry_day, last_day))
            
            if today.date() >= expiry_this_month.date():
                # Move to next month
                if today.month == 12:
                    expiry = datetime(today.year + 1, 1, expiry_day)
                else:
                    expiry = datetime(today.year, today.month + 1, expiry_day)
            else:
                expiry = expiry_this_month
            
            return max(1, (expiry - today).days)
        except:
            return 30  # Default


class ImprovedSignalGenerator:
    """Generate high-accuracy trading signals"""
    
    def __init__(self):
        self.ta = ImprovedTechnicalAnalysis()
        self.options_calc = OptionsCalculator()
    
    def fetch_data(self, period: str = "60d", interval: str = "1h") -> Optional[pd.DataFrame]:
        """Fetch Natural Gas data"""
        try:
            ticker = yf.Ticker("NG=F")
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                # Try alternative ticker
                ticker = yf.Ticker("CL=F")  # Crude oil as proxy
                df = ticker.history(period=period, interval=interval)
                
            if df.empty:
                return None
            
            df.columns = [col.lower() for col in df.columns]
            return df
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all technical indicators with error handling"""
        try:
            # EMAs
            for period in [9, 21, 50, 200]:
                try:
                    df[f'ema_{period}'] = ta.trend.EMAIndicator(df['close'], window=period).ema_indicator()
                except:
                    df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
            
            # RSI
            try:
                df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
            except:
                df['rsi'] = 50  # Neutral default
            
            # MACD
            try:
                macd = ta.trend.MACD(df['close'])
                df['macd'] = macd.macd()
                df['macd_signal'] = macd.macd_signal()
                df['macd_histogram'] = macd.macd_diff()
            except:
                df['macd'] = 0
                df['macd_signal'] = 0
                df['macd_histogram'] = 0
            
            # Bollinger Bands
            try:
                bb = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
                df['bb_upper'] = bb.bollinger_hband()
                df['bb_middle'] = bb.bollinger_mavg()
                df['bb_lower'] = bb.bollinger_lband()
                df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
            except:
                df['bb_upper'] = df['close'] * 1.02
                df['bb_middle'] = df['close']
                df['bb_lower'] = df['close'] * 0.98
                df['bb_width'] = 0.04
            
            # ATR
            try:
                df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
            except:
                df['atr'] = (df['high'] - df['low']).rolling(14).mean()
            
            # ADX
            try:
                adx = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=14)
                df['adx'] = adx.adx()
                df['di_plus'] = adx.adx_pos()
                df['di_minus'] = adx.adx_neg()
            except:
                df['adx'] = 25
                df['di_plus'] = 25
                df['di_minus'] = 25
            
            # Stochastic
            try:
                stoch = ta.momentum.StochasticOscillator(df['high'], df['low'], df['close'])
                df['stoch_k'] = stoch.stoch()
                df['stoch_d'] = stoch.stoch_signal()
            except:
                df['stoch_k'] = 50
                df['stoch_d'] = 50
            
            # Supertrend
            df = self.ta.calculate_supertrend(df, Config.SUPERTREND_PERIOD, Config.SUPERTREND_MULTIPLIER)
            
            # Ichimoku
            df = self.ta.calculate_ichimoku(df)
            
            # VWAP
            if 'volume' in df.columns and df['volume'].sum() > 0:
                df['vwap'] = self.ta.calculate_vwap(df)
            else:
                df['vwap'] = df['close']
                
        except Exception as e:
            print(f"Error calculating indicators: {e}")
        
        # Fill NaN values with sensible defaults
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        return df
    
    def calculate_signal_score(self, df: pd.DataFrame) -> Tuple[int, List[str], str]:
        """Calculate comprehensive signal score with multiple confirmations"""
        try:
            current = df.iloc[-1]
            prev = df.iloc[-2]
            
            score = 50  # Start neutral
            reasons = []
            
            # 1. Trend Analysis (Weight: 25%)
            # Supertrend
            if 'supertrend_direction' in current and not pd.isna(current['supertrend_direction']):
                if current['supertrend_direction'] == 1:
                    score += 8
                    reasons.append("✅ Supertrend: BULLISH")
                elif current['supertrend_direction'] == -1:
                    score -= 8
                    reasons.append("❌ Supertrend: BEARISH")
            
            # EMA Alignment
            if current['close'] > current.get('ema_21', current['close']) > current.get('ema_50', current['close']):
                score += 7
                reasons.append("✅ EMA Alignment: Bullish")
            elif current['close'] < current.get('ema_21', current['close']) < current.get('ema_50', current['close']):
                score -= 7
                reasons.append("❌ EMA Alignment: Bearish")
            
            # EMA 200
            if 'ema_200' in current and not pd.isna(current['ema_200']):
                if current['close'] > current['ema_200']:
                    score += 5
                    reasons.append("✅ Above 200 EMA: Long-term Bullish")
                else:
                    score -= 5
                    reasons.append("❌ Below 200 EMA: Long-term Bearish")
            
            # ADX Trend Strength
            if 'adx' in current and not pd.isna(current['adx']) and current['adx'] > 25:
                if current.get('di_plus', 0) > current.get('di_minus', 0):
                    score += 5
                    reasons.append(f"✅ Strong Uptrend (ADX: {current['adx']:.1f})")
                else:
                    score -= 5
                    reasons.append(f"❌ Strong Downtrend (ADX: {current['adx']:.1f})")
            
            # 2. Momentum Analysis (Weight: 25%)
            # RSI
            if 'rsi' in current and not pd.isna(current['rsi']):
                if current['rsi'] < 30:
                    score += 10
                    reasons.append(f"✅ RSI Oversold ({current['rsi']:.1f})")
                elif current['rsi'] < 40:
                    score += 5
                    reasons.append(f"✅ RSI Low ({current['rsi']:.1f})")
                elif current['rsi'] > 70:
                    score -= 10
                    reasons.append(f"❌ RSI Overbought ({current['rsi']:.1f})")
                elif current['rsi'] > 60:
                    score -= 5
                    reasons.append(f"❌ RSI High ({current['rsi']:.1f})")
            
            # MACD
            if 'macd' in current and 'macd_signal' in current:
                if current['macd'] > current['macd_signal']:
                    if 'macd' in prev and prev['macd'] <= prev.get('macd_signal', 0):
                        score += 8
                        reasons.append("✅ MACD Bullish Crossover")
                    else:
                        score += 4
                        reasons.append("✅ MACD Above Signal")
                else:
                    if 'macd' in prev and prev['macd'] >= prev.get('macd_signal', 0):
                        score -= 8
                        reasons.append("❌ MACD Bearish Crossover")
                    else:
                        score -= 4
                        reasons.append("❌ MACD Below Signal")
            
            # Stochastic
            if 'stoch_k' in current and not pd.isna(current['stoch_k']):
                if current['stoch_k'] < 20:
                    score += 5
                    reasons.append("✅ Stochastic Oversold")
                elif current['stoch_k'] > 80:
                    score -= 5
                    reasons.append("❌ Stochastic Overbought")
            
            # 3. Volatility & Price Position
            # Bollinger Bands
            if 'bb_upper' in current and 'bb_lower' in current:
                bb_position = (current['close'] - current['bb_lower']) / (current['bb_upper'] - current['bb_lower'])
                
                if bb_position < 0.1:
                    score += 5
                    reasons.append("✅ Price at Lower BB - Potential Bounce")
                elif bb_position > 0.9:
                    score -= 5
                    reasons.append("❌ Price at Upper BB - Potential Reversal")
            
            # Candlestick Patterns
            patterns = self.ta.detect_candlestick_patterns(df)
            
            if patterns.get('bullish_engulfing'):
                score += 5
                reasons.append("✅ Bullish Engulfing Pattern")
            if patterns.get('bearish_engulfing'):
                score -= 5
                reasons.append("❌ Bearish Engulfing Pattern")
            if patterns.get('hammer'):
                score += 4
                reasons.append("✅ Hammer Pattern")
            if patterns.get('shooting_star'):
                score -= 4
                reasons.append("❌ Shooting Star Pattern")
            
            # Determine trend
            if score >= 70:
                trend = "STRONG UPTREND"
            elif score >= 55:
                trend = "UPTREND"
            elif score >= 45:
                trend = "SIDEWAYS"
            elif score >= 30:
                trend = "DOWNTREND"
            else:
                trend = "STRONG DOWNTREND"
            
            # Cap score between 0 and 100
            score = max(0, min(100, score))
            
            return score, reasons, trend
            
        except Exception as e:
            print(f"Error calculating signal score: {e}")
            return 50, ["⚠️ Error in signal calculation"], "NEUTRAL"
    
    def generate_option_recommendation(self, current_price: float, signal_score: int, 
                                        atr: float, iv: float = None) -> Tuple[OptionRecommendation, OptionRecommendation]:
        """Generate specific option recommendations with strike prices"""
        try:
            if iv is None:
                iv = Config.DEFAULT_IV / 100
            else:
                iv = iv / 100
            
            days_to_exp = self.options_calc.days_to_expiry()
            T = days_to_exp / 365
            r = Config.RISK_FREE_RATE
            
            # Get strike prices
            strikes = self.options_calc.get_strike_prices(current_price, num_strikes=5)
            
            # Find ATM strike
            atm_strike = min(strikes, key=lambda x: abs(x - current_price))
            atm_index = strikes.index(atm_strike)
            
            # Determine best strikes based on signal
            is_bullish = signal_score >= 55
            
            if is_bullish:
                # For bullish - recommend slightly OTM call, ATM put for hedging
                ce_strike = atm_strike  # ATM Call
                pe_strike = strikes[max(0, atm_index - 1)] if atm_index > 0 else atm_strike  # Slightly ITM Put
                
                ce_action = "BUY"
                pe_action = "SELL"  # Can sell put for premium if bullish
            else:
                # For bearish - recommend slightly OTM put, ATM call for hedging
                pe_strike = atm_strike  # ATM Put
                ce_strike = strikes[min(len(strikes)-1, atm_index + 1)] if atm_index < len(strikes)-1 else atm_strike  # Slightly ITM Call
                
                ce_action = "SELL"  # Can sell call for premium if bearish
                pe_action = "BUY"
            
            # Calculate option prices using Black-Scholes
            ce_data = self.options_calc.black_scholes(current_price, ce_strike, T, r, iv, 'CE')
            pe_data = self.options_calc.black_scholes(current_price, pe_strike, T, r, iv, 'PE')
            
            # Calculate targets and stop losses for options
            lot_size = Config.MCX_NG_LOT_SIZE
            
            # CE Recommendation
            ce_entry = max(0.01, ce_data['price'])  # Ensure minimum price
            if ce_action == "BUY":
                ce_target = ce_entry * 1.5  # 50% profit target
                ce_sl = ce_entry * 0.7  # 30% stop loss
                ce_max_profit = (ce_target - ce_entry) * lot_size
                ce_max_loss = ce_entry * lot_size
            else:  # SELL
                ce_target = ce_entry * 0.5  # Buy back at 50% of premium
                ce_sl = ce_entry * 1.5  # Stop if premium increases 50%
                ce_max_profit = ce_entry * lot_size
                ce_max_loss = (ce_sl - ce_entry) * lot_size
            
            ce_breakeven = ce_strike + ce_entry if ce_action == "BUY" else ce_strike + ce_entry
            
            ce_recommendation = OptionRecommendation(
                strike_price=ce_strike,
                option_type="CE",
                action=ce_action,
                entry_price=round(ce_entry, 2),
                target_price=round(ce_target, 2),
                stop_loss=round(ce_sl, 2),
                lot_size=lot_size,
                margin_required=round(ce_entry * lot_size if ce_action == "BUY" else ce_entry * lot_size * 3, 2),
                max_profit=round(ce_max_profit, 2),
                max_loss=round(abs(ce_max_loss), 2),
                breakeven=round(ce_breakeven, 2),
                probability_of_profit=ce_data['prob_itm'] if ce_action == "BUY" else 100 - ce_data['prob_itm']
            )
            
            # PE Recommendation
            pe_entry = max(0.01, pe_data['price'])  # Ensure minimum price
            if pe_action == "BUY":
                pe_target = pe_entry * 1.5
                pe_sl = pe_entry * 0.7
                pe_max_profit = (pe_target - pe_entry) * lot_size
                pe_max_loss = pe_entry * lot_size
            else:  # SELL
                pe_target = pe_entry * 0.5
                pe_sl = pe_entry * 1.5
                pe_max_profit = pe_entry * lot_size
                pe_max_loss = (pe_sl - pe_entry) * lot_size
            
            pe_breakeven = pe_strike - pe_entry if pe_action == "BUY" else pe_strike - pe_entry
            
            pe_recommendation = OptionRecommendation(
                strike_price=pe_strike,
                option_type="PE",
                action=pe_action,
                entry_price=round(pe_entry, 2),
                target_price=round(pe_target, 2),
                stop_loss=round(pe_sl, 2),
                lot_size=lot_size,
                margin_required=round(pe_entry * lot_size if pe_action == "BUY" else pe_entry * lot_size * 3, 2),
                max_profit=round(pe_max_profit, 2),
                max_loss=round(abs(pe_max_loss), 2),
                breakeven=round(pe_breakeven, 2),
                probability_of_profit=pe_data['prob_itm'] if pe_action == "BUY" else 100 - pe_data['prob_itm']
            )
            
            return ce_recommendation, pe_recommendation
            
        except Exception as e:
            print(f"Error generating option recommendation: {e}")
            # Return default recommendations
            default_rec = OptionRecommendation(
                strike_price=current_price,
                option_type="CE",
                action="BUY",
                entry_price=5.0,
                target_price=7.5,
                stop_loss=3.5,
                lot_size=Config.MCX_NG_LOT_SIZE,
                margin_required=6250,
                max_profit=3125,
                max_loss=1875,
                breakeven=current_price + 5,
                probability_of_profit=50
            )
            return default_rec, default_rec
    
    def generate_signal(self) -> Optional[TradeSignal]:
        """Generate complete trading signal"""
        try:
            # Fetch data
            df = self.fetch_data(period="60d", interval="1h")
            
            if df is None or len(df) < 50:
                print("Insufficient data for analysis")
                return None
            
            # Calculate indicators
            df = self.calculate_indicators(df)
            
            # Get current values
            current = df.iloc[-1]
            current_price = float(current['close'])
            atr = float(current.get('atr', current_price * 0.02))  # Default 2% if ATR not available
            
            # Calculate signal score
            signal_score, reasons, trend = self.calculate_signal_score(df)
            
            # Determine signal type
            if signal_score >= 80:
                signal_type = SignalType.STRONG_BUY
            elif signal_score >= 60:
                signal_type = SignalType.BUY
            elif signal_score >= 40:
                signal_type = SignalType.NEUTRAL
            elif signal_score >= 20:
                signal_type = SignalType.SELL
            else:
                signal_type = SignalType.STRONG_SELL
            
            # Calculate entry/exit levels
            is_bullish = signal_score >= 50
            
            if is_bullish:
                entry = current_price
                stop_loss = current_price - (atr * 2)
                target_1 = current_price + (atr * 1.5)
                target_2 = current_price + (atr * 2.5)
                target_3 = current_price + (atr * 4)
            else:
                entry = current_price
                stop_loss = current_price + (atr * 2)
                target_1 = current_price - (atr * 1.5)
                target_2 = current_price - (atr * 2.5)
                target_3 = current_price - (atr * 4)
            
            risk = abs(entry - stop_loss)
            reward = abs(target_2 - entry)
            risk_reward = reward / risk if risk > 0 else 0
            
            # Get option recommendations
            ce_rec, pe_rec = self.generate_option_recommendation(current_price, signal_score, atr)
            
            # Compile indicators
            indicators = {}
            for key in ['rsi', 'macd', 'macd_signal', 'atr', 'adx', 'ema_9', 'ema_21', 'ema_50', 
                       'bb_upper', 'bb_lower', 'stoch_k', 'stoch_d']:
                if key in current:
                    value = current[key]
                    if not pd.isna(value):
                        indicators[key] = round(float(value), 4)
                    else:
                        indicators[key] = 0
                else:
                    indicators[key] = 0
            
            # Add supertrend direction
            if 'supertrend_direction' in current and not pd.isna(current['supertrend_direction']):
                indicators['supertrend_direction'] = 'BULLISH' if current['supertrend_direction'] == 1 else 'BEARISH'
            else:
                indicators['supertrend_direction'] = 'NEUTRAL'
            
            # Get pivot points
            pivots = self.ta.calculate_pivot_points(df)
            for key, value in pivots.items():
                indicators[key] = round(float(value), 4)
            
            return TradeSignal(
                timestamp=datetime.now(),
                signal_type=signal_type,
                current_price=round(current_price, 2),
                signal_strength=signal_score,
                trend=trend,
                entry_price=round(entry, 2),
                stop_loss=round(stop_loss, 2),
                target_1=round(target_1, 2),
                target_2=round(target_2, 2),
                target_3=round(target_3, 2),
                risk_reward=round(risk_reward, 2),
                indicators=indicators,
                ce_recommendation=ce_rec,
                pe_recommendation=pe_rec,
                reasoning=reasons
            )
            
        except Exception as e:
            print(f"Error generating signal: {e}")
            return None


class ImprovedBacktester:
    """Improved backtesting engine with realistic conditions"""
    
    def __init__(self, initial_capital: float = 100000):
        self.initial_capital = initial_capital
        self.signal_gen = ImprovedSignalGenerator()
    
    def run_backtest(self, period: str = "1y") -> Dict:
        """Run comprehensive backtest"""
        try:
            df = self.signal_gen.fetch_data(period=period, interval="1d")
            
            if df is None or len(df) < 100:
                return {"error": "Insufficient data for backtesting"}
            
            df = self.signal_gen.calculate_indicators(df)
            
            capital = self.initial_capital
            trades = []
            position = None
            max_capital = capital
            min_capital = capital
            
            for i in range(60, len(df) - 1):
                try:
                    current_df = df.iloc[:i+1].copy()
                    current_price = float(df.iloc[i]['close'])
                    next_price = float(df.iloc[i+1]['close'])
                    atr = float(df.iloc[i].get('atr', current_price * 0.02))
                    
                    score, _, _ = self.signal_gen.calculate_signal_score(current_df)
                    
                    if position is None:
                        # Entry logic - only enter on strong signals
                        if score >= 70:  # Strong buy
                            position = {
                                'type': 'LONG',
                                'entry': current_price,
                                'stop_loss': current_price - (atr * 2),
                                'target': current_price + (atr * 3),
                                'entry_date': df.index[i],
                                'score': score
                            }
                        elif score <= 30:  # Strong sell
                            position = {
                                'type': 'SHORT',
                                'entry': current_price,
                                'stop_loss': current_price + (atr * 2),
                                'target': current_price - (atr * 3),
                                'entry_date': df.index[i],
                                'score': score
                            }
                    else:
                        # Exit logic
                        if position['type'] == 'LONG':
                            # Stop loss hit
                            if next_price <= position['stop_loss']:
                                pnl_pct = (position['stop_loss'] - position['entry']) / position['entry']
                                pnl = capital * 0.1 * pnl_pct  # 10% position size
                                trades.append({
                                    'type': 'LONG',
                                    'entry': position['entry'],
                                    'exit': position['stop_loss'],
                                    'pnl': pnl,
                                    'pnl_pct': pnl_pct * 100,
                                    'exit_reason': 'STOP_LOSS',
                                    'entry_date': str(position['entry_date']),
                                    'exit_date': str(df.index[i+1])
                                })
                                capital += pnl
                                position = None
                            # Target hit
                            elif next_price >= position['target']:
                                pnl_pct = (position['target'] - position['entry']) / position['entry']
                                pnl = capital * 0.1 * pnl_pct
                                trades.append({
                                    'type': 'LONG',
                                    'entry': position['entry'],
                                    'exit': position['target'],
                                    'pnl': pnl,
                                    'pnl_pct': pnl_pct * 100,
                                    'exit_reason': 'TARGET',
                                    'entry_date': str(position['entry_date']),
                                    'exit_date': str(df.index[i+1])
                                })
                                capital += pnl
                                position = None
                            # Signal reversal
                            elif score <= 35:
                                pnl_pct = (next_price - position['entry']) / position['entry']
                                pnl = capital * 0.1 * pnl_pct
                                trades.append({
                                    'type': 'LONG',
                                    'entry': position['entry'],
                                    'exit': next_price,
                                    'pnl': pnl,
                                    'pnl_pct': pnl_pct * 100,
                                    'exit_reason': 'SIGNAL_REVERSAL',
                                    'entry_date': str(position['entry_date']),
                                    'exit_date': str(df.index[i+1])
                                })
                                capital += pnl
                                position = None
                        
                        else:  # SHORT position
                            if next_price >= position['stop_loss']:
                                pnl_pct = (position['entry'] - position['stop_loss']) / position['entry']
                                pnl = capital * 0.1 * pnl_pct
                                trades.append({
                                    'type': 'SHORT',
                                    'entry': position['entry'],
                                    'exit': position['stop_loss'],
                                    'pnl': pnl,
                                    'pnl_pct': pnl_pct * 100,
                                    'exit_reason': 'STOP_LOSS',
                                    'entry_date': str(position['entry_date']),
                                    'exit_date': str(df.index[i+1])
                                })
                                capital += pnl
                                position = None
                            elif next_price <= position['target']:
                                pnl_pct = (position['entry'] - position['target']) / position['entry']
                                pnl = capital * 0.1 * pnl_pct
                                trades.append({
                                    'type': 'SHORT',
                                    'entry': position['entry'],
                                    'exit': position['target'],
                                    'pnl': pnl,
                                    'pnl_pct': pnl_pct * 100,
                                    'exit_reason': 'TARGET',
                                    'entry_date': str(position['entry_date']),
                                    'exit_date': str(df.index[i+1])
                                })
                                capital += pnl
                                position = None
                            elif score >= 65:
                                pnl_pct = (position['entry'] - next_price) / position['entry']
                                pnl = capital * 0.1 * pnl_pct
                                trades.append({
                                    'type': 'SHORT',
                                    'entry': position['entry'],
                                    'exit': next_price,
                                    'pnl': pnl,
                                    'pnl_pct': pnl_pct * 100,
                                    'exit_reason': 'SIGNAL_REVERSAL',
                                    'entry_date': str(position['entry_date']),
                                    'exit_date': str(df.index[i+1])
                                })
                                capital += pnl
                                position = None
                        
                        max_capital = max(max_capital, capital)
                        min_capital = min(min_capital, capital)
                        
                except Exception as e:
                    print(f"Error in backtest loop: {e}")
                    continue
            
            # Calculate statistics
            if trades:
                winning_trades = [t for t in trades if t['pnl'] > 0]
                losing_trades = [t for t in trades if t['pnl'] <= 0]
                
                avg_win = np.mean([t['pnl'] for t in winning_trades]) if winning_trades else 0
                avg_loss = np.mean([t['pnl'] for t in losing_trades]) if losing_trades else 0
                
                max_drawdown = (max_capital - min_capital) / max_capital * 100 if max_capital > 0 else 0
                
                results = {
                    'total_trades': len(trades),
                    'winning_trades': len(winning_trades),
                    'losing_trades': len(losing_trades),
                    'win_rate': round(len(winning_trades) / len(trades) * 100, 2) if trades else 0,
                    'total_pnl': round(capital - self.initial_capital, 2),
                    'return_pct': round((capital - self.initial_capital) / self.initial_capital * 100, 2),
                    'final_capital': round(capital, 2),
                    'avg_win': round(avg_win, 2),
                    'avg_loss': round(avg_loss, 2),
                    'profit_factor': round(abs(avg_win / avg_loss), 2) if avg_loss != 0 else 0,
                    'max_drawdown': round(max_drawdown, 2),
                    'trades': trades[-10:] if trades else []  # Last 10 trades
                }
            else:
                results = {
                    'total_trades': 0,
                    'winning_trades': 0,
                    'losing_trades': 0,
                    'win_rate': 0,
                    'total_pnl': 0,
                    'return_pct': 0,
                    'final_capital': capital,
                    'avg_win': 0,
                    'avg_loss': 0,
                    'profit_factor': 0,
                    'max_drawdown': 0,
                    'trades': []
                }
            
            return results
            
        except Exception as e:
            print(f"Backtest error: {e}")
            return {
                'error': f'Backtest failed: {str(e)}',
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0,
                'total_pnl': 0,
                'return_pct': 0,
                'final_capital': self.initial_capital,
                'avg_win': 0,
                'avg_loss': 0,
                'profit_factor': 0,
                'max_drawdown': 0,
                'trades': []
            }