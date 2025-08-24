#!/usr/bin/env python3
"""
Simple deployment script for Lab Exercise 7 Streamlit App
"""

import subprocess
import sys
import os

def main():
    """Deploy the Streamlit application"""
    print("🚀 Deploying Lab Exercise 7: Code-Based LLMs")
    print("=" * 50)
    
    # Check if streamlit is installed
    try:
        import streamlit
        print(f"✅ Streamlit {streamlit.__version__} is installed")
    except ImportError:
        print("❌ Streamlit not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "streamlit"])
    
    # Check if all requirements are met
    print("\n📦 Checking requirements...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
        print("✅ All requirements are satisfied")
    except subprocess.CalledProcessError:
        print("⚠️ Some requirements may have conflicts")
    
    # Launch the app
    print("\n🌐 Launching Streamlit application...")
    print("📱 The web interface will open in your browser")
    print("🔗 If it doesn't open automatically, go to: http://localhost:8501")
    print("⏹️  Press Ctrl+C to stop the application")
    print("=" * 50)
    
    # Run streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
        "--server.port", "8501",
        "--server.address", "localhost"
    ])

if __name__ == "__main__":
    main()
