--------------------------- MODULE SqliteLtapSI ---------------------------
EXTENDS Naturals, FiniteSets, Sequences

CONSTANTS
    MaxLsn,       \* Maximum transaction LSN to model-check (e.g. 4)
    EpochReaders, \* Optional explicit guards protecting all later epochs
    Readers       \* Set of concurrent OLAP reader IDs (e.g. {"r1", "r2"})

VARIABLES
    walFrame,           \* Latest committed WAL frame (SQLite logical state)
    walDurable,         \* Latest fsynced WAL frame
    ckptFrame,          \* Latest checkpointed WAL frame (truncated up to here)
    manifestLsn,        \* Latest in-memory Manifest LSN published by Log Applier
    manifestDurable,    \* Latest fsynced Manifest LSN on disk
    globalEpoch,        \* EBR global epoch counter
    readerEpoch,        \* [r \in Readers -> 0..MaxLsn] (0 = inactive)
    readerSnapLsn,      \* [r \in Readers -> 0..MaxLsn] (pinned snapshot LSN)
    liveSegments,       \* Set of segment epochs currently allocated (not freed)
    retiredSegments     \* Set of segment epochs retired and awaiting EBR reclamation

vars == <<walFrame, walDurable, ckptFrame, manifestLsn, manifestDurable,
          globalEpoch, readerEpoch, readerSnapLsn, liveSegments, retiredSegments>>

TypeOK ==
    /\ walFrame \in 0..MaxLsn
    /\ walDurable \in 0..MaxLsn
    /\ ckptFrame \in 0..MaxLsn
    /\ manifestLsn \in 0..MaxLsn
    /\ manifestDurable \in 0..MaxLsn
    /\ globalEpoch \in 1..(MaxLsn + 2)
    /\ readerEpoch \in [Readers -> 0..(MaxLsn + 2)]
    /\ readerSnapLsn \in [Readers -> 0..MaxLsn]
    /\ liveSegments \subseteq 0..(MaxLsn + 2)
    /\ retiredSegments \subseteq 0..(MaxLsn + 2)

Init ==
    /\ walFrame = 0
    /\ walDurable = 0
    /\ ckptFrame = 0
    /\ manifestLsn = 0
    /\ manifestDurable = 0
    /\ globalEpoch = 1
    /\ readerEpoch = [r \in Readers |-> 0]
    /\ readerSnapLsn = [r \in Readers |-> 0]
    /\ liveSegments = {1}
    /\ retiredSegments = {}

\* 1. OLTP Writer commits a new transaction to SQLite WAL (post-WAL-append)
OltpCommit ==
    /\ walFrame < MaxLsn
    /\ walFrame' = walFrame + 1
    /\ UNCHANGED <<walDurable, ckptFrame, manifestLsn, manifestDurable,
                   globalEpoch, readerEpoch, readerSnapLsn, liveSegments, retiredSegments>>

\* 2. OS flushes WAL frames to durable storage (fsync)
WalFsync ==
    /\ walDurable < walFrame
    /\ walDurable' = walFrame
    /\ UNCHANGED <<walFrame, ckptFrame, manifestLsn, manifestDurable,
                   globalEpoch, readerEpoch, readerSnapLsn, liveSegments, retiredSegments>>

\* 3. Background Log Applier ingests next WAL frame, swaps Manifest, advances EBR epoch
ApplierApply ==
    /\ manifestLsn < walFrame
    /\ globalEpoch < MaxLsn + 2
    /\ manifestLsn' = manifestLsn + 1
    /\ globalEpoch' = globalEpoch + 1
    /\ liveSegments' = liveSegments \cup {globalEpoch + 1}
    /\ retiredSegments' = retiredSegments \cup {globalEpoch}
    /\ UNCHANGED <<walFrame, walDurable, ckptFrame, manifestDurable, readerEpoch, readerSnapLsn>>

\* 4. Manifest fsync gated strictly on WAL durability (Saboteur #6 fix: no split-brain!)
ManifestFsync ==
    /\ manifestDurable < manifestLsn
    /\ manifestDurable < walDurable
    /\ manifestDurable' = IF manifestLsn <= walDurable THEN manifestLsn ELSE walDurable
    /\ UNCHANGED <<walFrame, walDurable, ckptFrame, manifestLsn,
                   globalEpoch, readerEpoch, readerSnapLsn, liveSegments, retiredSegments>>

\* 5. Bounded PASSIVE WAL Checkpointer (Saboteur #5 fix: never truncates un-applied frames!)
BoundedCheckpoint ==
    /\ ckptFrame < manifestDurable
    /\ ckptFrame' = manifestDurable
    /\ UNCHANGED <<walFrame, walDurable, manifestLsn, manifestDurable,
                   globalEpoch, readerEpoch, readerSnapLsn, liveSegments, retiredSegments>>

\* 6. Reader pins one manifest, optionally under an explicit epoch guard
ReaderBegin(r) ==
    /\ readerEpoch[r] = 0
    /\ readerEpoch' = [readerEpoch EXCEPT ![r] = globalEpoch]
    /\ readerSnapLsn' = [readerSnapLsn EXCEPT ![r] = manifestLsn]
    /\ UNCHANGED <<walFrame, walDurable, ckptFrame, manifestLsn, manifestDurable,
                   globalEpoch, liveSegments, retiredSegments>>

\* 7. Reader releases its snapshot and any explicit epoch guard
ReaderEnd(r) ==
    /\ readerEpoch[r] > 0
    /\ readerEpoch' = [readerEpoch EXCEPT ![r] = 0]
    /\ readerSnapLsn' = [readerSnapLsn EXCEPT ![r] = 0]
    /\ UNCHANGED <<walFrame, walDurable, ckptFrame, manifestLsn, manifestDurable,
                   globalEpoch, liveSegments, retiredSegments>>

\* 8. An exact pin protects its own snapshot. An epoch guard also protects later retirements.
EbrReclaim ==
    /\ \E seg \in retiredSegments :
        /\ \A r \in Readers : readerEpoch[r] = 0 \/
             (IF r \in EpochReaders THEN seg < readerEpoch[r] ELSE seg # readerEpoch[r])
        /\ retiredSegments' = retiredSegments \ {seg}
        /\ liveSegments' = liveSegments \ {seg}
    /\ UNCHANGED <<walFrame, walDurable, ckptFrame, manifestLsn, manifestDurable,
                   globalEpoch, readerEpoch, readerSnapLsn>>

\* 9. Crash & Power-Loss Recovery: volatile state lost; durable WAL & Manifest survive
CrashAndRecover ==
    /\ walFrame' = walDurable
    /\ manifestLsn' = manifestDurable
    /\ readerEpoch' = [r \in Readers |-> 0]
    /\ readerSnapLsn' = [r \in Readers |-> 0]
    /\ liveSegments' = {globalEpoch}
    /\ retiredSegments' = {}
    /\ UNCHANGED <<walDurable, ckptFrame, manifestDurable, globalEpoch>>

Next ==
    \/ OltpCommit
    \/ WalFsync
    \/ ApplierApply
    \/ ManifestFsync
    \/ BoundedCheckpoint
    \/ \E r \in Readers : ReaderBegin(r)
    \/ \E r \in Readers : ReaderEnd(r)
    \/ EbrReclaim
    \/ CrashAndRecover

Spec == Init /\ [][Next]_vars

\* ==================== SAFETY INVARIANTS ====================

\* Invariant 1 (Snapshot Isolation): Every active OLAP reader sees a prefix of committed OLTP state
SnapshotIsolationInv ==
    \A r \in Readers : readerEpoch[r] > 0 => readerSnapLsn[r] <= manifestLsn /\ manifestLsn <= walFrame

\* Invariant 2 (No Use-After-Free / EBR Safety): Active reader's pinned epoch is ALWAYS live
NoUseAfterFreeInv ==
    \A r \in Readers : readerEpoch[r] > 0 => readerEpoch[r] \in liveSegments

\* Invariant 3 (No WAL Truncation Data Loss - Saboteur #5): Checkpointer never overtakes durable Manifest
NoLostWalFramesInv ==
    ckptFrame <= manifestDurable

\* Invariant 4 (No Split-Brain Durability - Saboteur #6): Durable Manifest never overtakes durable WAL
NoSplitBrainDurabilityInv ==
    manifestDurable <= walDurable

=============================================================================
