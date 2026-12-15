# Strategy Pipeline & Functions Overview

This document explains the core pipeline executed in the `main()` function of `strategy.py`, detailing the background and mechanics of each major step.

## 1. `get_high_beta_targets`
**Background:** The strategy predicts the directional movement of a highly liquid, broad ETF (like SOXL) because it contains cleaner, macroeconomic signals. However, we construct a portfolio from its constituent stocks.
**Functioning:** Calculates the Dimson-adjusted Beta of potential target stocks against the source ETF using 1-minute data. It filters for stocks that have a beta greater than a minimum threshold, returning a mapping of these "amplification targets".

**Parameters:**
| Parameter | Description | Effect on Strategy |
| :--- | :--- | :--- |
| `etf_ticker` | Symbol of the source ETF (e.g., "SOXL"). | Determines the baseline macroeconomic signal. |
| `stock_tickers` | List of potential target stocks. | Defines the universe of tradable assets. |
| `api` | Data source API identifier (e.g. "alpaca"). | Determines where historical price data is fetched from. |
| `start_date` / `end_date` | Date range for data ingestion. | Defines the historical period for beta calculation. |
| `min_beta` | Minimum beta threshold required. | A higher value creates a more volatile portfolio that heavily amplifies the ETF signal. |

## 2. `prepare_etf_data`
**Background:** Financial time series data is noisy and non-stationary. Machine learning models require stationary data to learn consistent patterns.
**Functioning:** Ingests raw ETF price data and engineers technical features (RSI, Garman-Klass Volatility, Time-of-Day sine/cosine waves, etc.). Crucially, it applies **Fractional Differentiation** to transform non-stationary price series into stationary features while retaining maximum memory/correlation to the original prices, utilizing local MD5 hash caching to save computation time.

**Parameters:**
| Parameter | Description | Effect on Strategy |
| :--- | :--- | :--- |
| `ticker` | The ETF symbol to engineer features for. | Dictates the core price series used for feature generation. |
| `api`, `start_date`, `end_date` | Data ingestion parameters. | Defines the scope of the training and testing data. |
| `market_ticker` | Baseline market ticker (e.g., "QQQ"). | Adds cross-asset macro context features to the dataset. |
| `target_horizon_minutes` | The number of minutes into the future the model predicts. | Used to align internal feature offsets. |

## 3. `prepare_exact_portfolio_returns`
**Background:** We need a highly exact, continuous "ground truth" target for the neural network to optimize against.
**Functioning:** This generates the `exact_y_true` target array—a custom, dynamic index return.
1. **Risk Parity Weights:** Calculates 30-day rolling daily volatility for each stock and assigns inverse volatility weights (1/σ), normalized to sum to 1.0. This ensures high-volatility stocks don't dominate the target.
2. **Idiosyncratic Veto:** Calculates the 60-minute rolling mean of each stock's residual return against the ETF. If the residual falls below -0.05%, the stock is "vetoed" (weight set to 0.0) to filter out stock-specific crashes or bad news, re-normalizing the remaining weights.
3. **Target Matrix:** Returns both the final normalized weight matrix and the continuous index returns, dropping the first 30 days of NaNs.

**Parameters:**
| Parameter | Description | Effect on Strategy |
| :--- | :--- | :--- |
| `beta_map` | Dictionary of selected stocks and their betas. | Determines which stocks form the target index. |
| `api`, `start_date`, `end_date` | Data ingestion parameters. | Defines the historical period. |
| `etf_closes_series` | The 1-minute close prices of the ETF. | Used to calculate the baseline for the idiosyncratic veto residuals. |
| `target_horizon_minutes` | The forward rolling window. | Determines how far ahead the future returns are calculated. |

## 4. `build_and_train_lstm`
**Background:** The core predictive engine. We use a Sequence-to-Sequence LSTM architecture that outputs a continuous portfolio allocation weight between -1.0 (Full Short) and 1.0 (Full Long).
**Functioning:** 
- **Contiguous Batching:** Uses `create_seq2seq_chunks` to split data into chronological sequences using `as_strided` for extreme speed.
- **Architecture:** A `return_sequences=True` LSTM feeding into a `TimeDistributed(Dense(activation='tanh'))` layer, capped by a custom `SoftThreshold` layer to act as a trainable dead-zone.
- **Loss Function:** Uses `differentiable_sharpe_loss`. It mathematically simulates Gross PnL and exact Component Turnover based on the model's continuous weight changes, optimizing for the highest possible Sharpe Ratio (Mean Net PnL / Std Net PnL).

**Parameters:**
| Parameter | Description | Effect on Strategy |
| :--- | :--- | :--- |
| `train_df`, `val_df` | Engineered feature DataFrames. | The inputs for the model. |
| `train_returns`, `val_returns` | The 31D exact target matrix. | Contains the exact custom index returns and the 30 underlying component weights. |
| `look_back` | Sequence window size (e.g., 390 mins). | Gives the model historical context. A full 390 captures an entire trading day. |
| `target_horizon` | The forward simulation step size. | The model downsamples its sequence outputs to match this horizon (e.g., 5 mins) to calculate turnover accurately. |
| `transaction_cost` | The execution friction (e.g. 0.04%). | Used by the Sharpe loss function to heavily penalize overtrading and turnover. |
| `keep_top_pct` | Volatility drop parameter. | Filters out the least volatile chunks of the day to focus training on meaningful price action. |

## 5. `simulate`
**Background:** A highly optimized, vectorized execution layer to evaluate the trained model on unseen test data.
**Functioning:** 
- Uses `np.lib.stride_tricks.as_strided` to generate sliding windows instantly in memory.
- Batch predicts the entire test set at once.
- Applies a `SoftThreshold` hard cap to zero out microscopic weights (< 0.02).
- Applies `apply_hysteresis` to ignore tiny fluctuations in model conviction unless they cross a `delta_threshold`.
- Calculates **True Basket Turnover** by tracking the absolute changes of the 30 individual underlying stock weights, applying the `transaction_cost` only to the fraction of the portfolio that actually rotated.

**Parameters:**
| Parameter | Description | Effect on Strategy |
| :--- | :--- | :--- |
| `etf_features` | The holdout test dataset. | Market conditions for the blind test. |
| `future_returns` | The 31D target matrix for the test set. | Used to calculate the exact Net PnL of the model's continuous allocations. |
| `lstm_model`, `feature_scaler` | Pipeline components. | Used for data scaling and inference. |
| `transaction_cost` | Execution friction. | Determines the exact dollar cost applied to portfolio turnover. |
| `look_back`, `target_horizon` | Sequence parameters. | Ensure windows are built to the exact shape the LSTM expects, and simulation steps align with the target. |
| `sim_points` | Number of minutes to simulate. | Defines the length of the backtest. |

## 6. `summary`
**Background:** Aggregates backtest results into a professional financial report.
**Functioning:** Calculates Total Gross PnL, Total Net PnL, Max Drawdown, Annualized Continuous Sharpe Ratio, and Directional Exposure (Time spent Long/Short vs Neutral). It also exports a `results/last_run_trades.csv` log of every portfolio allocation change.

**Parameters:**
| Parameter | Description | Effect on Strategy |
| :--- | :--- | :--- |
| `probs`, `target_weights`, `net_returns_array`, `exact_y_true`, `timestamps` | Simulation outputs. | The arrays containing the execution history. |
| `transaction_cost`, `target_horizon` | Strategy definitions. | Used to contextualize the summary metrics. |

## 7. `run_monte_carlo_permutation_test`
**Background:** Validates the statistical significance of the strategy's predictive edge against pure chance.
**Functioning:** Takes the exact continuous weights generated by the model and randomly shuffles their order 10,000 times against the historical timeline. It calculates the resulting Net PnL and Expectancy for each random run, generating a normal distribution to prove the model's sequence of weights has a significant p-value (e.g., p=0.0000).

**Parameters:**
| Parameter | Description | Effect on Strategy |
| :--- | :--- | :--- |
| `actual_target_weights`, `exact_y_true_test_set` | Simulation outputs. | The real-world performance to beat. |
| `transaction_cost` | Trading friction. | Applied to random shuffles. |
| `num_permutations` | Number of random shuffles. | High numbers (10,000) yield stable, rigorous p-values. |
| `plot` | Boolean flag. | Saves a histogram to `monte_carlo_results.png`. |