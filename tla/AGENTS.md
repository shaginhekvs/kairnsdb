# tla/ — Formal TLA+ Safety Specification

## Scope
- `SqliteLtapSI.tla` / `SqliteLtapSI.cfg`: Models concurrent OLTP WAL commits, async WAL fsync, Log Applier manifest swaps, bounded `PASSIVE` checkpoints, concurrent EBR readers, EBR reclamation, and crash/power-loss recovery.

## Verified Safety Invariants
1. `TypeOK`
2. `SnapshotIsolationInv`: Active readers always observe a consistent prefix of committed OLTP state (`readerSnapLsn[r] <= walFrame`).
3. `NoUseAfterFreeInv`: Active readers' pinned epochs always remain in `liveSegments`.
4. `NoLostWalFramesInv`: `ckptFrame <= manifestDurable` (checkpointer never truncates un-applied WAL frames).
5. `NoSplitBrainDurabilityInv`: `manifestDurable <= walDurable`.

## Running TLC
Download `tla2tools.jar` (v1.7.1 for Java 8 or v1.8.0+ for Java 11+) into `tla/` (gitignored) and run:
```bash
java -XX:+UseParallelGC -cp tla/tla2tools.jar tlc2.TLC -workers auto -config tla/SqliteLtapSI.cfg tla/SqliteLtapSI.tla
```
Expected: 195,874 states generated, 31,426 distinct states, depth 20, **0 errors**.
