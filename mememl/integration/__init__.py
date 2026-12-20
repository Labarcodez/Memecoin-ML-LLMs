"""Advisory integration layer between the trained models and the Grok-Memecoin-Trader bots.

Nothing in this package places orders, calls the network or reads keys. It is paper-only and advisory:
V.E.R.O.N.I.C.A keeps veto power over everything it returns.

``policy`` is stdlib-only. ``scorer`` imports lightgbm / pandas lazily, so ``import mememl.integration`` is cheap.
"""
