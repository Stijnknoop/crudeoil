# 📊 MANTRA: Layered Z-Score Session Report (2026-12-17)

* **Strategy Architecture:** `MULTI-SLOT GRID WITH VEILIGE ZONE BREAK-EVEN STOP`
* **Filters:** Expected Win (`>=0.15%`) | Dwell Block (`10m`) | Cluster Exit (`30m`) | BE Trigger (`|Z|=0.5`)

### 📈 Session Key Performance Metrics
* **Total Scaled Batches Executed:** 11
* **Batch Win Rate:** 9.09%
* **Net Portfolio Session Yield (10x Leveraged Portfolio):** **-1.0843%**

### 📜 Session Transaction Ledger
| Slot | Entry Time | Exit Time | US500 Pos | Entry US500 | Exit US500 | Gold Pos | Entry GOLD | Exit GOLD | PnL Trade Combination | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Slot 1** | 09:08 | 09:38 | `SHORT` | 7020.90 | 7032.00 | `LONG` | 3672.06 | 3674.56 | **-0.0450%** | `CRITICAL_DWELL_TIME_EXCEEDED` |
| **Slot 1** | 14:06 | 14:26 | `LONG` | 7066.00 | 7054.30 | `SHORT` | 3696.14 | 3690.70 | **-0.0092%** | `BREAK_EVEN_PROTECTION_EXIT` |
| **Slot 2** | 14:07 | 14:26 | `LONG` | 7064.30 | 7054.30 | `SHORT` | 3695.46 | 3690.70 | **-0.0064%** | `BREAK_EVEN_PROTECTION_EXIT` |
| **Slot 3** | 14:07 | 14:26 | `LONG` | 7064.30 | 7054.30 | `SHORT` | 3695.46 | 3690.70 | **-0.0064%** | `BREAK_EVEN_PROTECTION_EXIT` |
| **Slot 1** | 14:27 | 14:52 | `LONG` | 7054.30 | 7041.30 | `SHORT` | 3691.85 | 3674.03 | **0.1492%** | `MEAN_REVERSION_CONVERGENCE` |
| **Slot 1** | 15:07 | 15:37 | `SHORT` | 7054.20 | 7080.70 | `LONG` | 3666.84 | 3670.09 | **-0.1435%** | `CRITICAL_DWELL_TIME_EXCEEDED` |
| **Slot 2** | 15:08 | 15:37 | `SHORT` | 7054.10 | 7080.70 | `LONG` | 3665.83 | 3670.09 | **-0.1304%** | `CRITICAL_DWELL_TIME_EXCEEDED` |
| **Slot 3** | 15:08 | 15:37 | `SHORT` | 7054.10 | 7080.70 | `LONG` | 3665.83 | 3670.09 | **-0.1304%** | `CRITICAL_DWELL_TIME_EXCEEDED` |
| **Slot 1** | 16:14 | 16:44 | `SHORT` | 7135.60 | 7132.10 | `LONG` | 3673.49 | 3671.36 | **-0.0045%** | `CRITICAL_DWELL_TIME_EXCEEDED` |
| **Slot 1** | 18:33 | 19:03 | `LONG` | 7168.50 | 7180.90 | `SHORT` | 3699.49 | 3712.09 | **-0.0838%** | `CRITICAL_DWELL_TIME_EXCEEDED` |
| **Slot 2** | 18:38 | 19:03 | `LONG` | 7168.00 | 7180.90 | `SHORT` | 3703.70 | 3712.09 | **-0.0233%** | `CRITICAL_DWELL_TIME_EXCEEDED` |
