# Aurora Robotics — LiFePO4 Battery Maintenance Guide

Each Aurora AMR-400 uses a hot-swappable **48V 20Ah LiFePO4** battery pack rated for **2,000 full charge cycles** to 80% State of Health (SoH).

## Charging & Long-Term Storage
- Standard dock charging uses 10A CC/CV to **54.4V** (100% SoC) in approximately 2 hours.
- For storage exceeding 30 days, discharge or charge packs to **50% SoC** and store between **10°C and 25°C**. Never store packs depleted below 10% SoC.

## Battery Management System (BMS) Fault Codes
- **`BMS-410` (Cell Imbalance > 80 mV):** Keep the pack docked on the balancing charger for 4 hours continuously. If cell delta remains above 80 mV after balancing, quarantine the pack and submit an RMA.
- **`BMS-502` (Over-Current Trip):** Triggered above 65A sustained draw; inspect wheel bearings for mechanical binding before clearing the fault.
