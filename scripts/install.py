"""
Installation script for Zero-Human ML Agent
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("🤖 Zero-Human ML Agent - Installation Script")
    print("=" * 50)
    
    print("\n📦 Installing required packages...")
    
    try:
        # Install requirements
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
        
        print("\n🚀 Installation complete!")
        print("\nTo run the application:")
        print("  streamlit run main.py")
        print("\nTo run the demo:")
        print("  python demo.py")
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        print("\nPlease try installing manually:")
        print("  pip install -r requirements.txt")
    except FileNotFoundError:
        print("❌ requirements.txt not found!")
        print("Please make sure you're in the correct directory.")

if __name__ == "__main__":
    install_requirements()
