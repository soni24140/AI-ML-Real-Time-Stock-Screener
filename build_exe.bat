@echo off
REM Build from an activated project virtual environment. Credentials remain in .env.
pyinstaller --noconfirm --onedir --name StockScreen --collect-all streamlit --add-data "app.py;." launcher.py
