# QuantRL-Agent

A reinforcement learning-based quantitative trading backtesting and training platform.

## Features

- **Data Processing**: Efficient handling of minute-level US stock data (2021-2026)
- **Feature Engineering**: Technical indicators using pandas-ta (RSI, MACD, Bollinger Bands, etc.)
- **RL Environment**: Custom Gymnasium trading environment with continuous action space
- **Multiple Algorithms**: Support for PPO, A2C, and DQN via stable-baselines3
- **Network Architectures**: MLP, 1D CNN, and Transformer feature extractors
- **Real-time Dashboard**: React-based UI for training visualization and backtesting

## Project Structure

```
D:\16_quant\
├── data/                    # Raw minute-level stock data
├── processed/               # Processed features (.pkl)
├── models/                  # Saved RL models
├── logs/                    # Training logs
├── config/                  # Configuration files
│   ├── settings.yaml       # Global settings
│   ├── stock_pool.yaml     # Default 30 stocks
│   └── features.yaml       # Feature configuration
├── backend/                 # Python backend
│   ├── data_processor/     # Data loading & feature engineering
│   ├── rl_engine/          # RL environment & agents
│   ├── api/                # FastAPI REST + WebSocket
│   └── core/               # Configuration & utilities
├── frontend/               # React frontend
└── scripts/                # Utility scripts
```

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment and install dependencies
python scripts/setup_env.py

# Or manually:
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Preprocess Data

```bash
# Process all stocks in default pool (30 stocks)
python scripts/preprocess_all.py

# Process specific stocks
python scripts/preprocess_all.py --symbols AAPL MSFT GOOGL

# Specify date range
python scripts/preprocess_all.py --start-date 2023-01-01 --end-date 2024-12-31
```

### 3. Start Backend

```bash
cd backend
python run.py

# API will be available at http://localhost:8000
# API docs at http://localhost:8000/docs
```

### 4. Start Frontend

```bash
cd frontend
npm install
npm run dev

# UI will be available at http://localhost:5173
```

## Configuration

### Stock Pool (config/stock_pool.yaml)

Default pool includes 30 popular US stocks:
- Tech: AAPL, MSFT, GOOGL, AMZN, NVDA, META, TSLA
- Finance: JPM, BAC, GS
- Healthcare: JNJ, UNH, PFE
- Consumer: WMT, HD, NKE, MCD
- Industrial: BA, CAT, GE
- Energy: XOM, CVX
- Semiconductors: AMD, INTC, AVGO, QCOM
- Others: DIS, NFLX, V

### Trading Environment (config/settings.yaml)

```yaml
environment:
  initial_balance: 100000    # Starting portfolio value
  commission_rate: 0.001     # 0.1% trading fee
  slippage_rate: 0.0005      # 0.05% slippage
  lookback_window: 60        # Historical bars in state
```

### Training Settings

```yaml
training:
  algorithm: PPO             # PPO, A2C, or DQN
  network_arch: mlp          # mlp, cnn, or transformer
  learning_rate: 0.0003
  batch_size: 64             # Optimized for RTX 4050 6GB
  total_timesteps: 1000000
```

## API Endpoints

### Data
- `GET /api/stocks` - List available stocks
- `GET /api/stocks/pool` - Get stock pool
- `GET /api/stocks/{symbol}/candle` - K-line data
- `GET /api/stocks/{symbol}/features` - Technical indicators

### Training
- `POST /api/training/start` - Start training task
- `GET /api/training/{task_id}/status` - Get training status
- `POST /api/training/{task_id}/stop` - Stop training

### Backtest
- `POST /api/backtest/run` - Execute backtest
- `GET /api/backtest/{task_id}/result` - Get results

### WebSocket
- `ws://localhost:8000/ws/training/{task_id}` - Training progress
- `ws://localhost:8000/ws/backtest/{task_id}` - Backtest progress

## RL Environment

### Action Space
- Continuous: `[-1, 1]`
- `-1.0`: Full short position
- `0.0`: Flat (no position)
- `+1.0`: Full long position
- Intermediate values represent partial positions

### State Space
- Historical window: `(lookback_window, num_features)`
- Account state: `[position_ratio, unrealized_pnl%, cash_ratio]`

### Reward Function
```
reward = portfolio_return - commission_cost - slippage - volatility_penalty
```

## Development

### Running Tests
```bash
pytest tests/
```

### GPU Support
Requires CUDA 12.x compatible GPU. Configured for RTX 4050 6GB with:
- `batch_size: 64`
- `gradient_checkpointing: true`

## Requirements

- Python 3.10+
- Node.js 18+
- CUDA 12.x (for GPU training)

## License

MIT License
