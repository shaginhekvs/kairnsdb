# Glossary

Plain-language definitions of the SQLite internals, columnar execution concepts, and systems primitives used in KairnsDB.

- **Arrow C Data Interface (`ArrowArrayStream`)**: A binary-stable C ABI for exchanging zero-copy columnar batches across languages (C++, Rust, Python) without serialization.
- **BumpArena**: A fast pointer-bumping memory allocator over thread-local 2 MB slabs that frees an entire query's scratch allocations in $O(1)$ time with zero `malloc`/`free` lock contention.
- **Epoch-Based Reclamation (EBR)**: A lock-free memory-reclamation scheme where analytical readers publish a logical epoch timestamp via a single atomic store; retired snapshots are freed only after all active readers advance past that epoch.
- **Frame-of-Reference (FOR) BitPacking**: Columnar integer compression that stores each value as a compact bit-width offset from the segment minimum.
- **LTAP (Lake Transactional/Analytical Processing)**: Architectural pattern decoupling OLTP and OLAP compute over a unified commit lineage without external ETL pipelines.
- **Persistent `MTLBuffer` Pinning**: Caching Apple Metal GPU buffer handles inside immutable L1 segments at compaction time so zero-copy `newBufferWithBytesNoCopy` avoids per-query IOKit GPU page-table pinning overhead.
- **`sqlite3_preupdate_hook`**: SQLite C callback fired immediately before each row-level `INSERT`, `UPDATE`, or `DELETE`, supplying old and new column values. Does *not* fire on `SAVEPOINT`/`ROLLBACK TO` rollbacks.
- **`sqlite3_wal_hook`**: SQLite C callback fired *after* committed transaction frames are appended to the Write-Ahead Log (`-wal`), used by KairnsDB to publish staged row deltas safely.
- **Substrait**: A cross-language, cross-engine binary serialization format for relational query plans.
- **WAL Read-Mark (`aReadMark[i]`)**: A shared-memory bookmark in SQLite's WAL index recording the oldest WAL frame an active reader still needs. Long-running OLAP queries pin read-marks, starving checkpoints and causing unbounded WAL bloat.
- **`xBestIndex`**: SQLite's virtual-table query-planning callback for negotiating single-table filter predicates and scan costs. It cannot push down multi-table joins or `GROUP BY` aggregations.
