"""Polymarket US (CFTC-regulated exchange) paper-trading integration for the NFL game forecasts.

Polymarket US only: the public gateway (https://gateway.polymarket.us) and the authenticated
API (https://api.polymarket.us) through the official `polymarket-us` SDK. Never the
international CLOB / Gamma API.

Modules:
  config   - [polymarket] settings (settings.toml), validated like nflmodel/config.py
  client   - SDK wrapper: public reads, credential handling, the live-trading refusal
  markets  - NFL game markets: parsing, team-code mapping, matching to forecasts, order books
  edge     - fees, expected payout, edge per contract, no-vig consensus
  sizing   - fractional Kelly with per-trade, weekly-exposure and depth caps
  paper    - the hash-chained paper ledger and settlement metrics
  run      - the command line: `python -m polymarket.run {paper,settle,live}`
"""
