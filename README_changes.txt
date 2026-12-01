AITW miscible-fluid reference implementation - BPO update

Changes made
- BPO added as the default AITW initiator.
- BPO reference kinetics added: lnA 33.3943 and Ea 127.360 kJ/mol, fitted to the documented assumed half-lives (10 h at 73 C and 1 h at 92 C).
- Effective BPO gas_yield set to 0.3 mol CO2-equivalent/mol BPO.
- Initiator-specific gas_S_factor implemented; BPO uses 35 and azo initiators use 1.
- Bubble ratio is evaluated at the initial cure state as well as after each time step.
- The 0.2 s time-step floor that could override kinetic/thermal accuracy limits was removed.
- Method description aligned with the implementation.
- screen_config.json selects BPO by default.

Verification
- python3 screen.py --selftest: passed, including BPO 10 h half-life at 73 C.
- BPO screen run: completed (96 cases).
- python3 optimize.py --config screen_config.json --check: passed; 24 settings, 0 non-monotone.

Scope note
The BPO gas yield and gas-solubility factor remain explicit reference-model placeholders, as stated in the method description. No new measurements or calibration are assumed.
