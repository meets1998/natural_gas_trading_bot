"""
Natural Gas Trading Web Application
For Indian Market (MCX) - With Real-Time Data
"""

from flask import Flask, render_template, jsonify, request
from trading_engine import ImprovedSignalGenerator, ImprovedBacktester, OptionsCalculator
from data_fetcher import RealTimeDataFetcher, MCXDataSimulator
from config import Config
from datetime import datetime
import json
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = Config.SECRET_KEY

# Initialize components
signal_generator = ImprovedSignalGenerator()
backtester = ImprovedBacktester()
options_calc = OptionsCalculator()
data_fetcher = RealTimeDataFetcher()
mcx_simulator = MCXDataSimulator()


@app.route('/')
def index():
    """Main dashboard"""
    return render_template('index.html')


@app.route('/api/price')
def get_price():
    """Get current real-time price"""
    try:
        price_data = data_fetcher.get_current_price()
        mcx_data = mcx_simulator.get_mcx_price()
        
        return jsonify({
            'success': True,
            'data': {
                **price_data,
                'mcx_price': mcx_data['mcx_price'],
                'contract_value': mcx_data['contract_value'],
                'lot_size': mcx_data['lot_size']
            }
        })
    except Exception as e:
        print(f"Error in /api/price: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/signal')
def get_signal():
    """Get current trading signal"""
    try:
        signal = signal_generator.generate_signal()
        
        if signal is None:
            return jsonify({
                'error': 'Unable to generate signal. Please try again.',
                'suggestion': 'Market may be closed or data temporarily unavailable.'
            }), 500
        
        # Get real-time price
        price_data = data_fetcher.get_current_price()
        
        signal_data = {
            'timestamp': signal.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'signal_type': signal.signal_type.value,
            'current_price': signal.current_price,
            'current_price_inr': price_data.get('price_inr', signal.current_price * 8.3),
            'signal_strength': signal.signal_strength,
            'trend': signal.trend,
            'entry_price': signal.entry_price,
            'stop_loss': signal.stop_loss,
            'target_1': signal.target_1,
            'target_2': signal.target_2,
            'target_3': signal.target_3,
            'risk_reward': signal.risk_reward,
            'indicators': signal.indicators,
            'reasoning': signal.reasoning,
            'market_status': price_data.get('market_status', 'Unknown'),
            'data_source': price_data.get('source', 'Yahoo Finance'),
            'ce_recommendation': {
                'strike_price': signal.ce_recommendation.strike_price,
                'option_type': signal.ce_recommendation.option_type,
                'action': signal.ce_recommendation.action,
                'entry_price': signal.ce_recommendation.entry_price,
                'target_price': signal.ce_recommendation.target_price,
                'stop_loss': signal.ce_recommendation.stop_loss,
                'lot_size': signal.ce_recommendation.lot_size,
                'margin_required': signal.ce_recommendation.margin_required,
                'max_profit': signal.ce_recommendation.max_profit,
                'max_loss': signal.ce_recommendation.max_loss,
                'breakeven': signal.ce_recommendation.breakeven,
                'probability_of_profit': signal.ce_recommendation.probability_of_profit
            },
            'pe_recommendation': {
                'strike_price': signal.pe_recommendation.strike_price,
                'option_type': signal.pe_recommendation.option_type,
                'action': signal.pe_recommendation.action,
                'entry_price': signal.pe_recommendation.entry_price,
                'target_price': signal.pe_recommendation.target_price,
                'stop_loss': signal.pe_recommendation.stop_loss,
                'lot_size': signal.pe_recommendation.lot_size,
                'margin_required': signal.pe_recommendation.margin_required,
                'max_profit': signal.pe_recommendation.max_profit,
                'max_loss': signal.pe_recommendation.max_loss,
                'breakeven': signal.pe_recommendation.breakeven,
                'probability_of_profit': signal.pe_recommendation.probability_of_profit
            },
            'days_to_expiry': options_calc.days_to_expiry()
        }
        
        return jsonify(signal_data)
    
    except Exception as e:
        print(f"Error in /api/signal: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/strikes')
def get_strikes():
    """Get all available strike prices"""
    try:
        price = request.args.get('price', type=float)
        
        if price is None:
            price_data = data_fetcher.get_current_price()
            price = price_data.get('price_inr', 250)
        
        strikes = mcx_simulator.get_strike_prices(price, num_strikes=10)
        
        days_to_exp = options_calc.days_to_expiry()
        T = max(days_to_exp / 365, 1/365)
        r = Config.RISK_FREE_RATE
        iv = Config.DEFAULT_IV / 100
        
        strike_data = []
        for strike in strikes:
            if strike > 0:
                ce_data = options_calc.black_scholes(price, strike, T, r, iv, 'CE')
                pe_data = options_calc.black_scholes(price, strike, T, r, iv, 'PE')
                
                diff = abs(strike - price)
                if diff < 2.5:
                    moneyness = 'ATM'
                elif strike < price:
                    moneyness = 'ITM-CE'
                else:
                    moneyness = 'OTM-CE'
                
                strike_data.append({
                    'strike': strike,
                    'ce_price': ce_data['price'],
                    'ce_delta': ce_data['delta'],
                    'ce_prob_itm': ce_data['prob_itm'],
                    'pe_price': pe_data['price'],
                    'pe_delta': pe_data['delta'],
                    'pe_prob_itm': pe_data['prob_itm'],
                    'moneyness': moneyness
                })
        
        return jsonify({
            'current_price': price,
            'days_to_expiry': days_to_exp,
            'strikes': strike_data,
            'iv': Config.DEFAULT_IV,
            'lot_size': Config.MCX_NG_LOT_SIZE
        })
    
    except Exception as e:
        print(f"Error in /api/strikes: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/backtest')
def run_backtest():
    """Run backtest"""
    try:
        period = request.args.get('period', '1y')
        results = backtester.run_backtest(period=period)
        return jsonify(results)
    except Exception as e:
        print(f"Error in /api/backtest: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/calculate_option')
def calculate_option():
    """Calculate option price for given parameters"""
    try:
        spot = request.args.get('spot', type=float)
        strike = request.args.get('strike', type=float)
        days = request.args.get('days', type=int, default=options_calc.days_to_expiry())
        iv = request.args.get('iv', type=float, default=Config.DEFAULT_IV)
        option_type = request.args.get('type', 'CE').upper()
        
        if spot is None:
            price_data = data_fetcher.get_current_price()
            spot = price_data.get('price_inr', 250)
        
        if strike is None:
            return jsonify({'error': 'Missing strike price'}), 400
        
        if spot <= 0 or strike <= 0:
            return jsonify({'error': 'Spot and strike must be positive numbers'}), 400
        
        T = max(days / 365, 1/365)
        r = Config.RISK_FREE_RATE
        
        result = options_calc.black_scholes(spot, strike, T, r, iv/100, option_type)
        result['spot'] = spot
        result['strike'] = strike
        result['days_to_expiry'] = days
        result['iv'] = iv
        result['option_type'] = option_type
        result['lot_size'] = Config.MCX_NG_LOT_SIZE
        result['margin_required'] = round(result['price'] * Config.MCX_NG_LOT_SIZE, 2)
        
        return jsonify(result)
    
    except Exception as e:
        print(f"Error in /api/calculate_option: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    try:
        # Quick check if data fetching works
        price_data = data_fetcher.get_current_price()
        
        return jsonify({
            'status': 'healthy',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'version': '2.1.0',
            'data_source': price_data.get('source', 'Unknown'),
            'market_status': price_data.get('market_status', 'Unknown'),
            'last_price': price_data.get('price_inr', 0)
        })
    except Exception as e:
        return jsonify({
            'status': 'degraded',
            'error': str(e),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'True').lower() == 'true'
    
    print("\n" + "="*60)
    print("🔥 NATURAL GAS TRADING SYSTEM - MCX INDIA")
    print("="*60)
    print(f"\n🌐 Starting web server on port {port}...")
    print(f"📍 Open your browser: http://127.0.0.1:{port}")
    print("\n⏳ Press Ctrl+C to stop the server\n")
    
    app.run(debug=debug, host='0.0.0.0', port=port)