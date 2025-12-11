"""
Simple Flask API for Vibration Analysis
Deploy this to a free service like Railway, Render, or Replit
Then call it from n8n Cloud via HTTP Request node
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
from scipy import signal
from scipy.fft import fft, fftfreq
from datetime import datetime
import io

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests from n8n

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Vibration Analysis API',
        'version': '1.0'
    })

@app.route('/analyze', methods=['POST'])
def analyze_vibration():
    """
    Analyze vibration data from CSV
    
    Request body:
    {
        "csv_data": "time,vibration\n0.0,2.5\n...",
        "machine_name": "Motor-Pump-001",
        "rpm": 1800
    }
    """
    try:
        # Get request data
        data = request.get_json()
        csv_data = data.get('csv_data')
        machine_name = data.get('machine_name', 'Unknown')
        rated_rpm = data.get('rpm', 1800)
        
        if not csv_data:
            return jsonify({'error': 'No CSV data provided'}), 400
        
        # Parse CSV
        df = pd.read_csv(io.StringIO(csv_data))
        
        if 'time' not in df.columns or 'vibration' not in df.columns:
            return jsonify({'error': 'CSV must have "time" and "vibration" columns'}), 400
        
        # Convert to float
        df['time'] = df['time'].astype(float)
        df['vibration'] = df['vibration'].astype(float)
        
        # Calculate sampling rate
        time_diff = df['time'].diff().mean()
        sampling_rate = 1 / time_diff if time_diff > 0 else 25600
        rated_hz = rated_rpm / 60
        
        # Time domain analysis
        vibration = df['vibration'].values
        rms = float(np.sqrt(np.mean(vibration**2)))
        peak = float(np.max(np.abs(vibration)))
        crest_factor = float(peak / rms if rms > 0 else 0)
        kurtosis = float(pd.Series(vibration).kurtosis())
        
        # FFT Analysis
        n = len(vibration)
        window = signal.windows.hann(n)
        vibration_windowed = vibration * window
        yf = fft(vibration_windowed)
        xf = fftfreq(n, 1/sampling_rate)[:n//2]
        spectrum = 2.0/n * np.abs(yf[:n//2])
        
        # Find peaks
        peak_indices = signal.find_peaks(spectrum, height=np.max(spectrum)*0.1)[0][:5]
        peak_freqs = xf[peak_indices].tolist()
        peak_amps = spectrum[peak_indices].tolist()
        
        # ISO 10816-3 condition assessment
        if rms < 2.8:
            condition = 'Good'
            severity = 'low'
            alert_level = 4
        elif rms < 7.1:
            condition = 'Acceptable'
            severity = 'medium'
            alert_level = 3
        elif rms < 18.0:
            condition = 'Unsatisfactory'
            severity = 'high'
            alert_level = 2
        else:
            condition = 'Unacceptable'
            severity = 'critical'
            alert_level = 1
        
        # Fault detection
        top_fault = 'Unknown'
        top_fault_freq = 0
        if len(peak_freqs) > 0:
            dominant_freq = peak_freqs[0]
            top_fault_freq = dominant_freq
            
            if abs(dominant_freq - rated_hz) / rated_hz < 0.05:
                top_fault = f'Unbalance at {dominant_freq:.1f} Hz (1X RPM)'
            elif abs(dominant_freq - 2*rated_hz) / (2*rated_hz) < 0.05:
                top_fault = f'Misalignment at {dominant_freq:.1f} Hz (2X RPM)'
            elif dominant_freq > 10 * rated_hz:
                top_fault = f'High frequency fault at {dominant_freq:.1f} Hz (Bearing/Gear)'
            else:
                top_fault = f'Fault detected at {dominant_freq:.1f} Hz'
        
        # Recommendations
        if condition == 'Unacceptable':
            recommendation = 'Immediate shutdown and inspection required'
            timeline = 'Immediate (0-24 hours)'
            cost = 'High'
        elif condition == 'Unsatisfactory':
            recommendation = 'Schedule urgent maintenance'
            timeline = 'Within 1 week'
            cost = 'Medium'
        elif condition == 'Acceptable':
            recommendation = 'Plan preventive maintenance'
            timeline = 'Within 1-2 weeks'
            cost = 'Low-Medium'
        else:
            recommendation = 'Continue routine monitoring'
            timeline = 'Next scheduled inspection'
            cost = 'Low'
        
        # Prepare response
        result = {
            'success': True,
            'timestamp': datetime.now().isoformat(),
            'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'machine_name': machine_name,
            'rpm': rated_rpm,
            'condition': condition,
            'rms': round(rms, 2),
            'peak': round(peak, 2),
            'crest_factor': round(crest_factor, 2),
            'kurtosis': round(kurtosis, 2),
            'severity': severity,
            'alert_level': alert_level,
            'top_fault': top_fault,
            'top_fault_frequency': round(top_fault_freq, 1),
            'top_fault_severity': 'High' if rms > 7.1 else 'Medium' if rms > 2.8 else 'Low',
            'recommendation': recommendation,
            'timeline': timeline,
            'cost': cost,
            'priority': alert_level,
            'sampling_rate': round(float(sampling_rate), 0),
            'data_points': len(vibration),
            'peak_frequencies': [round(f, 1) for f in peak_freqs[:3]],
            'peak_amplitudes': [round(a, 2) for a in peak_amps[:3]]
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    # For local testing
    app.run(host='0.0.0.0', port=5000, debug=True)
