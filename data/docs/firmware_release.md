# Aurora Robotics — Firmware Release Notes (`v4.2.1`)

Firmware `v4.2.1` introduces deterministic CAN-FD motor timing and automatic A/B partition failover for Aurora AMR-400 fleets.

## Upgrade & OTA Rollback Procedure
- Verify checksum SHA-256 before staging an OTA bundle on the edge gateway.
- To roll back a failed slot immediately over USB or SSH maintenance shell, run:
  `aurora-cli ota rollback --slot previous --verify`
- Post-rollback health check must report `imu_drift < 0.02 deg/s` and `lidar_fps >= 20`.

## Known Bootloader Error Codes
- **`BOOT-204` (Slot Verification Mismatch):** Raised when an unsigned or truncated firmware image is written to Slot B. Resolve by re-flashing the signed `v4.2.1` package or invoking `aurora-cli ota rollback`.
- **`BOOT-309` (Watchdog Reset Loop):** Indicates two consecutive kernel panics within 90 seconds; the bootloader automatically reverts to Slot A after the third reset.
