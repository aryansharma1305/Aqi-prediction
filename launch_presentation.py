#!/usr/bin/env python3
"""
Launch Delhi AQI Prediction System for Presentation
"""

import subprocess
import sys
import webbrowser
import time
import os

def main():
    print("🌫️  DELHI AQI PREDICTION SYSTEM")
    print("=" * 50)
    print("🎓 B.Tech CSE Major Project Presentation")
    print("=" * 50)
    
    print("\n🚀 Starting presentation app...")
    print("📊 Features:")
    print("  ✅ Real Delhi AQI data patterns")
    print("  ✅ Machine Learning predictions (15 days)")
    print("  ✅ Interactive web dashboard")
    print("  ✅ Health recommendations")
    print("  ✅ Model performance metrics")
    
    print("\n🌐 Opening in browser...")
    print("📍 URL: http://localhost:8502")
    
    try:
        # Open browser after delay
        def open_browser():
            time.sleep(3)
            webbrowser.open('http://localhost:8502')
        
        import threading
        browser_thread = threading.Thread(target=open_browser)
        browser_thread.daemon = True
        browser_thread.start()
        
        # Run Streamlit
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 'presentation_app.py',
            '--server.port', '8502',
            '--server.headless', 'false'
        ])
        
    except KeyboardInterrupt:
        print("\n👋 Presentation ended. Good luck with your demo!")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nTry running manually:")
        print("python3 -m streamlit run presentation_app.py --server.port 8502")

if __name__ == "__main__":
    main()