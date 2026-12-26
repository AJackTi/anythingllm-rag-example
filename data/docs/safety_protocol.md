# Aurora Robotics — Hardware Safety Protocol (Pinned Policy)

This concise safety baseline governs all Aurora AMR-400 warehouse robots and should be **pinned** in every engineering workspace so safety limits are never dropped during chunk retrieval.

## Mandatory Operating Limits
- **Emergency Stop Code (`EST-01`):** Pressing any red physical E-STOP latch or sending `POST /safety/estop` cuts motor bus power within **80 ms** and engages mechanical spring brakes.
- **Maximum Payload:** Never exceed **12 kg** total deck load; center of gravity must remain within 15 cm of the chassis midpoint.
- **LiDAR Safety Zone:** Maintain a **1.5 m** dynamic deceleration envelope and a **0.45 m** hard-stop perimeter around personnel.
- **Thermal Shutdown:** Drive inverters automatically halt at **75°C** and require a 10-minute cooldown below 55°C before re-arming.
