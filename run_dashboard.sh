#!/bin/bash
# Script pour lancer le Dashboard Streamlit Quantamental
cd "$(dirname "$0")/projet_trading_options"
../.venv/bin/streamlit run app.py
