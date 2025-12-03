# ⚡ Zero-Shot Weather-Adaptive Energy Forecasting

**A Next-Generation Energy Grid Intelligence System powered by Foundation Models.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-v1.32-FF4B4B)
![AI](https://img.shields.io/badge/AI-Generative-purple)

## 📖 Overview
This project revolutionizes energy forecasting by moving away from traditional statistical models (ARIMA) and data-hungry Deep Learning (LSTMs) to **Foundation Models** (Amazon Chronos, Google TimesFM).

**Core Mission:** To build a **Weather-Adaptive** system that understands the physics of energy demand (e.g., Heatwave = High AC Load) and adapts instantly to new locations without extensive retraining (**Zero-Shot Forecasting**).

## 🚀 Key Features

### 🧠 Foundation Model Intelligence
- **Amazon Chronos (T5)**: Treats time-series as a language to predict future patterns.
- **Google TimesFM**: Decoder-only Transformer optimized for long-term trends.
- **Zero-Shot Learning**: Predicts for any city (Lisbon, Mumbai, NY) instantly.

### 🌤️ Weather-Adaptive
- Integrates **Real-Time Weather Data** (Open-Meteo API).
- Correlates Temperature, Cloud Cover, and Humidity with Energy Demand.

### 💻 Ultimate Dashboard
- **Live Prediction**: 24-hour ahead forecasts with physics-based solar simulation.
- **AI Assistant**: A Hybrid Chatbot (Expert Knowledge + Generative AI) to answer your questions.
- **Grid Master Game**: An interactive game to learn how to balance the grid.
- **Explainable AI (XAI)**: Visualizes why the model made a specific prediction.

## 🛠️ Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/yourusername/energy-forecasting.git
   cd energy-forecasting
   ```

2. **Set Up Virtual Environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 Usage

**Launch the Dashboard:**
```bash
python main.py --mode dashboard
```
*Navigate to `http://localhost:8501` in your browser.*

**Run Training Pipeline (Optional):**
```bash
python main.py --mode train --model chronos
```

## 📂 Project Structure
```
├── app/
│   └── dashboard.py       # Main Streamlit Application
├── src/
│   ├── data/              # Data Loading & Processing
│   ├── models/            # Chronos, TimesFM, Baselines
│   └── evaluation/        # Metrics & Analysis
├── data/                  # Datasets (UCI, Weather)
├── main.py                # Entry Point
└── requirements.txt       # Dependencies
```

## 🤖 AI Assistant
The dashboard features a **Generative AI Assistant**.
- **Expert Mode**: Answers questions about the project, models, and weather physics.
- **Generative Mode**: Uses a local LLM (`distilgpt2`) for open-ended conversation.

## 🕹️ Grid Master Game
Try the **Grid Master** tab in the dashboard!
- **Goal**: Keep grid frequency at 50Hz.
- **Challenge**: Manage Gas, Nuclear, and Battery supply against fluctuating Demand and Solar output.

---
**Developed by Aleta Binu** | © 2025
*Advancing Sustainable Energy with Artificial Intelligence.*
