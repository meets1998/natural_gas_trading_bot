"""
Configuration for Indian Natural Gas Trading System
"""

import os

class Config:
    # MCX Natural Gas Settings
    MCX_NG_LOT_SIZE = 1250  # mmBtu per lot
    MCX_NG_TICK_SIZE = 0.10  # Minimum price movement in INR
    MCX_NG_STRIKE_INTERVAL = 5  # Strike prices at Rs. 5 intervals
    
    # Trading Hours (IST)
    MARKET_OPEN = "09:00"
    MARKET_CLOSE = "23:30"
    
    # Risk Parameters
    MAX_RISK_PER_TRADE = 0.02  # 2% of capital
    DEFAULT_CAPITAL = 100000  # Rs. 1 Lakh
    
    # Technical Parameters
    RSI_PERIOD = 14
    RSI_OVERSOLD = 30
    RSI_OVERBOUGHT = 70
    
    SUPERTREND_PERIOD = 10
    SUPERTREND_MULTIPLIER = 3
    
    EMA_FAST = 9
    EMA_SLOW = 21
    EMA_TREND = 50
    
    ATR_PERIOD = 14
    
    # Signal Thresholds
    MIN_SIGNAL_STRENGTH = 65
    STRONG_SIGNAL_THRESHOLD = 80
    
    # Options Parameters
    DEFAULT_IV = 35  # Default Implied Volatility %
    RISK_FREE_RATE = 0.07  # 7% (Indian RBI repo rate approximate)
    
    # Expiry - MCX NG options expire on 25th of each month
    EXPIRY_DAY = 25
    
    # API Settings
    CACHE_TIMEOUT = 60  # seconds
    
    # Flask Settings
    SECRET_KEY = os.environ.get('SECRET_KEY', 'your-secret-key-here')
    DEBUG = os.environ.get('DEBUG', 'False').lower() == 'true'
    
    # Data refresh interval (seconds)
    REFRESH_INTERVAL = 30