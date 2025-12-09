"""
Real-Time Data Fetcher for Natural Gas
Supports multiple data sources
"""

import yfinance as yf
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, Tuple
import time
import json


class RealTimeDataFetcher:
    """Fetch real-time Natural Gas data from multiple sources"""
    
    def __init__(self):
        self.cache = {}
        self.cache_timeout = 60  # seconds
        self.last_fetch_time = None
        self.usd_inr_rate = 83.0  # Default, will be updated
        
    def get_usd_inr_rate(self) -> float:
        """Get current USD/INR exchange rate"""
        try:
            ticker = yf.Ticker("USDINR=X")
            data = ticker.history(period="1d")
            if not data.empty:
                self.usd_inr_rate = float(data['Close'].iloc[-1])
                return self.usd_inr_rate
        except Exception as e:
            print(f"Error fetching USD/INR rate: {e}")
        
        # Fallback: Try alternative source
        try:
            response = requests.get(
                "https://api.exchangerate-api.com/v4/latest/USD",
                timeout=5
            )
            if response.status_code == 200:
                data = response.json()
                self.usd_inr_rate = data['rates'].get('INR', 83.0)
                return self.usd_inr_rate
        except:
            pass
        
        return self.usd_inr_rate
    
    def fetch_natural_gas_data(self, period: str = "60d", interval: str = "1h") -> Optional[pd.DataFrame]:
        """
        Fetch Natural Gas data from Yahoo Finance
        Returns data in both USD and INR
        """
        cache_key = f"ng_{period}_{interval}"
        
        # Check cache
        if cache_key in self.cache:
            cached_data, cached_time = self.cache[cache_key]
            if (datetime.now() - cached_time).seconds < self.cache_timeout:
                return cached_data
        
        try:
            # Primary: Natural Gas Futures
            ticker = yf.Ticker("NG=F")
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                # Fallback: Try UNG ETF
                ticker = yf.Ticker("UNG")
                df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                print("Warning: No data received from Yahoo Finance")
                return None
            
            # Standardize column names
            df.columns = [col.lower() for col in df.columns]
            
            # Get USD/INR rate
            usd_inr = self.get_usd_inr_rate()
            
            # Add INR prices (MCX trades in INR per mmBtu)
            # MCX Natural Gas price ≈ NYMEX price * USD/INR / 10 (approximate conversion)
            conversion_factor = usd_inr / 10  # Approximate MCX conversion
            
            df['close_inr'] = df['close'] * conversion_factor
            df['open_inr'] = df['open'] * conversion_factor
            df['high_inr'] = df['high'] * conversion_factor
            df['low_inr'] = df['low'] * conversion_factor
            
            # Store in cache
            self.cache[cache_key] = (df, datetime.now())
            self.last_fetch_time = datetime.now()
            
            return df
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def get_current_price(self) -> Dict:
        """Get current Natural Gas price with all details"""
        try:
            ticker = yf.Ticker("NG=F")
            
            # Get real-time data
            info = ticker.info
            history = ticker.history(period="2d", interval="1m")
            
            if history.empty:
                history = ticker.history(period="5d", interval="1h")
            
            if history.empty:
                return self._get_fallback_price()
            
            current_price_usd = float(history['Close'].iloc[-1])
            prev_close_usd = float(history['Close'].iloc[-2]) if len(history) > 1 else current_price_usd
            
            # Get USD/INR rate
            usd_inr = self.get_usd_inr_rate()
            conversion_factor = usd_inr / 10
            
            current_price_inr = current_price_usd * conversion_factor
            prev_close_inr = prev_close_usd * conversion_factor
            
            change_usd = current_price_usd - prev_close_usd
            change_pct = (change_usd / prev_close_usd) * 100 if prev_close_usd > 0 else 0
            
            return {
                'price_usd': round(current_price_usd, 4),
                'price_inr': round(current_price_inr, 2),
                'prev_close_usd': round(prev_close_usd, 4),
                'prev_close_inr': round(prev_close_inr, 2),
                'change_usd': round(change_usd, 4),
                'change_inr': round(change_usd * conversion_factor, 2),
                'change_pct': round(change_pct, 2),
                'usd_inr_rate': round(usd_inr, 2),
                'high_usd': round(float(history['High'].max()), 4),
                'low_usd': round(float(history['Low'].min()), 4),
                'high_inr': round(float(history['High'].max()) * conversion_factor, 2),
                'low_inr': round(float(history['Low'].min()) * conversion_factor, 2),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'source': 'Yahoo Finance (NG=F)',
                'market_status': self._get_market_status()
            }
            
        except Exception as e:
            print(f"Error getting current price: {e}")
            return self._get_fallback_price()
    
    def _get_fallback_price(self) -> Dict:
        """Return fallback price data when API fails"""
        return {
            'price_usd': 2.50,
            'price_inr': 250.0,
            'prev_close_usd': 2.48,
            'prev_close_inr': 248.0,
            'change_usd': 0.02,
            'change_inr': 2.0,
            'change_pct': 0.8,
            'usd_inr_rate': 83.0,
            'high_usd': 2.55,
            'low_usd': 2.45,
            'high_inr': 255.0,
            'low_inr': 245.0,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'source': 'Fallback Data',
            'market_status': 'Unknown'
        }
    
    def _get_market_status(self) -> str:
        """Determine if market is open"""
        now = datetime.now()
        
        # MCX Trading Hours (IST): 9:00 AM - 11:30 PM (Mon-Fri)
        # Convert to check
        hour = now.hour
        weekday = now.weekday()
        
        if weekday >= 5:  # Saturday or Sunday
            return "Closed (Weekend)"
        
        if 9 <= hour < 23:
            return "Open"
        elif hour == 23 and now.minute <= 30:
            return "Open"
        else:
            return "Closed"
    
    def get_historical_data(self, days: int = 30) -> Optional[pd.DataFrame]:
        """Get historical daily data"""
        try:
            ticker = yf.Ticker("NG=F")
            df = ticker.history(period=f"{days}d", interval="1d")
            
            if df.empty:
                return None
            
            df.columns = [col.lower() for col in df.columns]
            
            # Add INR prices
            usd_inr = self.get_usd_inr_rate()
            conversion_factor = usd_inr / 10
            
            df['close_inr'] = df['close'] * conversion_factor
            
            return df
            
        except Exception as e:
            print(f"Error fetching historical data: {e}")
            return None


class MCXDataSimulator:
    """
    Simulate MCX-like data based on international prices
    This provides more realistic MCX Natural Gas prices
    """
    
    def __init__(self):
        self.base_fetcher = RealTimeDataFetcher()
        
    def get_mcx_price(self) -> Dict:
        """
        Get simulated MCX Natural Gas price
        MCX NG is priced in INR per mmBtu
        """
        intl_data = self.base_fetcher.get_current_price()
        
        # MCX Natural Gas typically trades at a premium/discount to NYMEX
        # Apply realistic MCX conversion
        mcx_price = intl_data['price_inr']
        
        # Add some realistic variation (MCX can have ±2% variance from conversion)
        import random
        variance = random.uniform(-0.02, 0.02)
        mcx_price = mcx_price * (1 + variance)
        
        return {
            'mcx_price': round(mcx_price, 2),
            'nymex_price_usd': intl_data['price_usd'],
            'usd_inr_rate': intl_data['usd_inr_rate'],
            'change_pct': intl_data['change_pct'],
            'timestamp': intl_data['timestamp'],
            'market_status': intl_data['market_status'],
            'lot_size': 1250,
            'tick_size': 0.10,
            'contract_value': round(mcx_price * 1250, 2)
        }
    
    def get_strike_prices(self, current_price: float, num_strikes: int = 10) -> list:
        """Generate MCX-style strike prices"""
        # MCX NG strikes are at Rs. 5 intervals
        interval = 5
        atm_strike = round(current_price / interval) * interval
        
        strikes = []
        for i in range(-num_strikes, num_strikes + 1):
            strike = atm_strike + (i * interval)
            if strike > 0:
                strikes.append(strike)
        
        return sorted(strikes)