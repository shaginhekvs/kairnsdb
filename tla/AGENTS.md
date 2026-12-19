# tla/ — Formal TLA+ Safety Specification

## Purpose
Formally models KairnSDB's concurrency and crash-recovery protocol (`SqliteLtapSI.tla` / `SqliteLtapSI.cfg`): concurrent OLTP WAL commits, async WAL fsync, Log Applier manifest swaps, bounded `PASSIVE` checkpoints, concurrent EBR readers, deferred garbage reclamation, and abrupt power-loss recovery.

## Core Safety Invariants
1. `TypeOK`
2. `SnapshotIsolationInv`: Active readers observe a consistent prefix of committed OLTP state (`readerSnapLsn[r] <= walFrame`).
3. `NoUseAfterFreeInv`: Every active reader's pinned epoch remains in `liveSegments`.
4. `NoLostWalFramesInv`: `ckptFrame <= manifestDurable` (checkpointer never truncates un-applied WAL frames).
5. `NoSplitBrainDurabilityInv`: `manifestDurable <= walDurable`.

## When to Update & How to Verify
Update `SqliteLtapSI.tla` whenever you modify the commit/publish ordering, WAL checkpointing protocol, EBR reclamation rules, or crash-recovery state machine. Download `tla2tools.jar` into `tla/` (gitignored) and run:
```bash
java -XX:+UseParallelGC -cp tla/tla2tools.jar tlc2.TLC -workers auto -config tla/SqliteLtapSI.cfg tla/SqliteLtapSI.tla
```
Any PR changing concurrency/durability invariants must pass TLC with **0 errors**.
