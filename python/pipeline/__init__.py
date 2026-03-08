"""Multi-stage stacking pipeline.

Stage 1: Walk-Forward base model training (per pair × style)
Stage 2: Backtest on OOS predictions + trade context collection
Stage 3: Meta-model (trade quality filter) training
"""
