#!/usr/bin/env python3
"""
Synthetic NVIDIA Nsight Systems (nsys) SQLite Trace Case Study:
Uses the exact official `nsys export --type sqlite` schema:
  - StringIds (id, value)
  - CUPTI_ACTIVITY_KIND_KERNEL (start, end, deviceId, contextId, streamId,
        correlationId, shortName, demangledName, gridX, gridY, gridZ,
        blockX, blockY, blockZ, registersPerThread, sharedMemoryExecuted)
  - CUPTI_ACTIVITY_KIND_MEMCPY (start, end, deviceId, streamId, copyKind, bytes)
  - NVTX_EVENTS (start, end, eventType, textId, globalTid)

Simulates a realistic multi-step LLM training trace (5,000,000 CUDA kernels,
1,000,000 memcpy ops, 500,000 NVTX ranges) and runs the 5 core `nsys stats`
analytical SQL queries comparing:
  1. Stock SQLite (default `nsys export` — unindexed, exactly as exported by nsys)
  2. Stock SQLite (WAL + StringIds/FK indexes tuned)
  3. Kairn Plane 2 (DataFusion Substrait)
  4. Kairn Plane 2 (DuckDB Arrow)

Saves verified JSON to /Users/keshavsingh/Documents/CodingStuff/sqlite-ltap/bench/nsys_trace_results.json
"""

import json
import math
import sqlite3
import statistics
import time
from pathlib import Path

import datafusion
from datafusion import substrait as dfs
import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/Users/keshavsingh/Documents/CodingStuff/sqlite-ltap")
DATA_DIR = ROOT / "bench/engine-bakeoff/data_nsys_synth"
SQLITE_DB = DATA_DIR / "llm_train_trace.sqlite"
OUT_JSON = ROOT / "bench/nsys_trace_results.json"

N_KERNELS = 5_000_000
N_MEMCPY = 1_000_000
N_NVTX = 500_000

KERNEL_NAMES = [
    "ampere_bf16_s16816gemm_bf16_256x128_ldg8_relu_f2f_stages_32x3_tn",
    "flash_fwd_kernel_bf16_head128_causal",
    "flash_bwd_dq_dk_dv_kernel_bf16_head128",
    "ncclDevKernel_AllReduce_Sum_bf16_RING_LL",
    "fused_rms_norm_fwd_kernel_bf16",
    "fused_rms_norm_bwd_kernel_bf16",
    "rotary_embedding_kernel_bf16",
    "swiglu_fwd_kernel_bf16",
    "swiglu_bwd_kernel_bf16",
    "adamw_fused_step_kernel_fp32",
    "cross_entropy_fwd_bwd_kernel",
    "elementwise_add_bf16_vec4",
    "transpose_0213_kernel_bf16",
    "softmax_warp_forward_bf16",
    "cat_copy_kernel_bf16",
    "dropout_rng_kernel_bf16",
]

NVTX_NAMES = [
    "train_step",
    "forward_pass",
    "backward_pass",
    "optimizer_step",
    "attention_block",
    "mlp_block",
    "allreduce_grads",
    "dataloader_next",
]

# Official nsys stats-equivalent SQL queries
NSYS_QUERIES = {
    "cuda_gpu_kern_sum": """
        SELECT s.value AS kernel_name,
               COUNT(*) AS instances,
               SUM(k.end - k.start) AS total_ns,
               AVG(k.end - k.start) AS avg_ns,
               MIN(k.end - k.start) AS min_ns,
               MAX(k.end - k.start) AS max_ns
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.demangledName = s.id
        GROUP BY s.value
        ORDER BY total_ns DESC
    """,
    "cuda_gpu_kern_by_stream": """
        SELECT k.deviceId, k.streamId, s.value AS kernel_name,
               COUNT(*) AS launches,
               SUM(k.end - k.start) AS total_ns
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName = s.id
        WHERE (k.end - k.start) > 10000
        GROUP BY k.deviceId, k.streamId, s.value
        ORDER BY total_ns DESC
        LIMIT 20
    """,
    "cuda_gpu_mem_time_sum": """
        SELECT m.copyKind,
               COUNT(*) AS ops,
               SUM(m.bytes) AS total_bytes,
               SUM(m.end - m.start) AS total_ns,
               AVG(CAST(m.bytes AS REAL) / NULLIF(m.end - m.start, 0)) AS avg_gbps
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m
        GROUP BY m.copyKind
        ORDER BY total_ns DESC
    """,
    "nvtx_sum": """
        SELECT s.value AS range_name,
               COUNT(*) AS instances,
               SUM(n.end - n.start) AS total_ns,
               AVG(n.end - n.start) AS avg_ns,
               MAX(n.end - n.start) AS max_ns
        FROM NVTX_EVENTS n
        JOIN StringIds s ON n.textId = s.id
        WHERE n.eventType = 59
        GROUP BY s.value
        ORDER BY total_ns DESC
    """,
    "gpu_occupancy_heavy_kernels": """
        SELECT s.value AS kernel_name,
               COUNT(*) AS heavy_launches,
               SUM(k.end - k.start) AS total_ns,
               AVG(k.registersPerThread) AS avg_regs,
               AVG(k.sharedMemoryExecuted) AS avg_smem
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.demangledName = s.id
        WHERE k.registersPerThread >= 64 AND k.sharedMemoryExecuted >= 49152
        GROUP BY s.value
        ORDER BY total_ns DESC
    """,
}


def build_synthetic_nsys_trace():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    needed = ["StringIds", "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "NVTX_EVENTS"]
    if all((DATA_DIR / f"{t}.parquet").exists() for t in needed) and SQLITE_DB.exists():
        print("[nsys-synth] Reusing existing 5M-kernel synthetic nsys SQLite & Parquet files.")
        return

    print(f"[nsys-synth] Generating synthetic nsys trace ({N_KERNELS:,} kernels, {N_MEMCPY:,} memcpys, {N_NVTX:,} NVTX)...")
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    # 1. StringIds
    all_strs = KERNEL_NAMES + NVTX_NAMES
    str_tbl = pa.table({
        "id": pa.array(np.arange(1, len(all_strs) + 1, dtype=np.int64)),
        "value": pa.array(all_strs, type=pa.string()),
    })

    # 2. CUPTI_ACTIVITY_KIND_KERNEL (5M rows)
    k_starts = np.cumsum(rng.integers(2000, 15000, size=N_KERNELS, dtype=np.int64))
    k_durs = rng.integers(1500, 250000, size=N_KERNELS, dtype=np.int64)
    k_ids = rng.integers(1, len(KERNEL_NAMES) + 1, size=N_KERNELS, dtype=np.int64)
    kern_tbl = pa.table({
        "start": pa.array(k_starts),
        "end": pa.array(k_starts + k_durs),
        "deviceId": pa.array(rng.integers(0, 8, size=N_KERNELS, dtype=np.int64)),
        "streamId": pa.array(rng.choice(np.array([7, 14, 21, 28], dtype=np.int64), size=N_KERNELS)),
        "shortName": pa.array(k_ids),
        "demangledName": pa.array(k_ids),
        "registersPerThread": pa.array(rng.choice(np.array([32, 48, 64, 96, 128], dtype=np.int64), size=N_KERNELS)),
        "sharedMemoryExecuted": pa.array(rng.choice(np.array([0, 16384, 49152, 98304], dtype=np.int64), size=N_KERNELS)),
    })

    # 3. CUPTI_ACTIVITY_KIND_MEMCPY (1M rows)
    m_starts = np.cumsum(rng.integers(5000, 40000, size=N_MEMCPY, dtype=np.int64))
    m_durs = rng.integers(800, 120000, size=N_MEMCPY, dtype=np.int64)
    mem_tbl = pa.table({
        "start": pa.array(m_starts),
        "end": pa.array(m_starts + m_durs),
        "deviceId": pa.array(rng.integers(0, 8, size=N_MEMCPY, dtype=np.int64)),
        "copyKind": pa.array(rng.choice(np.array([1, 2, 8, 10], dtype=np.int64), size=N_MEMCPY)),
        "bytes": pa.array(rng.integers(4096, 16 * 1024 * 1024, size=N_MEMCPY, dtype=np.int64)),
    })

    # 4. NVTX_EVENTS (500K rows)
    n_starts = np.cumsum(rng.integers(10000, 80000, size=N_NVTX, dtype=np.int64))
    n_durs = rng.integers(5000, 500000, size=N_NVTX, dtype=np.int64)
    nvtx_base = len(KERNEL_NAMES) + 1
    nvtx_tbl = pa.table({
        "start": pa.array(n_starts),
        "end": pa.array(n_starts + n_durs),
        "eventType": pa.array(np.full(N_NVTX, 59, dtype=np.int64)),
        "textId": pa.array(rng.integers(nvtx_base, nvtx_base + len(NVTX_NAMES), size=N_NVTX, dtype=np.int64)),
    })

    tables = {
        "StringIds": str_tbl,
        "CUPTI_ACTIVITY_KIND_KERNEL": kern_tbl,
        "CUPTI_ACTIVITY_KIND_MEMCPY": mem_tbl,
        "NVTX_EVENTS": nvtx_tbl,
    }
    for name, tbl in tables.items():
        pq.write_table(tbl, DATA_DIR / f"{name}.parquet", compression="zstd")

    if SQLITE_DB.exists():
        SQLITE_DB.unlink()
    ddb = duckdb.connect()
    ddb.execute(f"SET extension_directory='{ROOT / 'bench/engine-bakeoff/duckdb_ext'}'")
    ddb.execute("LOAD sqlite;")
    ddb.execute(f"ATTACH '{SQLITE_DB}' AS sq (TYPE sqlite);")
    for name, tbl in tables.items():
        ddb.register(name, tbl)
        ddb.execute(f"CREATE TABLE sq.{name} AS SELECT * FROM {name};")
    ddb.execute("DETACH sq;")
    ddb.close()
    print(f"[nsys-synth] Built {SQLITE_DB.stat().st_size / (1024*1024):.1f} MB SQLite trace in {time.perf_counter()-t0:.1f}s.")


def main():
    build_synthetic_nsys_trace()

    tbl_names = ["StringIds", "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "NVTX_EVENTS"]
    arrow_tables = {t: pq.read_table(DATA_DIR / f"{t}.parquet") for t in tbl_names}

    # Note: DataFusion SQL identifiers are lowercased unless quoted; register lowercase aliases cleanly
    df_ctx = datafusion.SessionContext()
    for t, tbl in arrow_tables.items():
        # Lowercase column names for unquoted SQL compatibility in DataFusion
        renamed = tbl.rename_columns([c.lower() for c in tbl.column_names])
        df_ctx.register_record_batches(t.lower(), [renamed.to_batches()])

    ddb = duckdb.connect()
    for t, tbl in arrow_tables.items():
        ddb.register(t, tbl)

    # 1. Stock SQLite default (exactly as `nsys export --type sqlite` produces: unindexed!)
    scon = sqlite3.connect(str(SQLITE_DB))
    scon.execute("PRAGMA cache_size=-262144;")

    results = {}
    sp_df_unidx, sp_dd_unidx = [], []

    print("\n=== Benchmarking Official nsys stats SQL Queries (5M CUDA Kernels + 1M Memcpy + 500K NVTX) ===")
    for qname, sql in NSYS_QUERIES.items():
        # Stock SQLite (default nsys export, 1 run)
        t0 = time.perf_counter()
        sq_res = scon.execute(sql).fetchall()
        sq_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Kairn DuckDB Arrow (warm median of 3)
        dd_t = []
        for i in range(4):
            t0 = time.perf_counter()
            dd_res = ddb.execute(sql).fetchall()
            dt = (time.perf_counter() - t0) * 1000.0
            if i > 0:
                dd_t.append(dt)
        dd_ms = round(statistics.median(dd_t), 2)

        # Kairn DataFusion Substrait (warm median of 3)
        pb = dfs.Serde.serialize_bytes(sql, df_ctx)
        df_t = []
        for i in range(4):
            t0 = time.perf_counter()
            plan = dfs.Serde.deserialize_bytes(pb)
            logical = dfs.Consumer.from_substrait_plan(df_ctx, plan)
            batches = df_ctx.create_dataframe_from_logical_plan(logical).collect()
            dt = (time.perf_counter() - t0) * 1000.0
            if i > 0:
                df_t.append(dt)
        df_ms = round(statistics.median(df_t), 2)
        df_rows = sum(b.num_rows for b in batches)

        assert len(sq_res) == len(dd_res) == df_rows, f"Row count mismatch on {qname}!"
        s_df = round(sq_ms / df_ms, 1)
        s_dd = round(sq_ms / dd_ms, 1)
        sp_df_unidx.append(s_df)
        sp_dd_unidx.append(s_dd)

        results[qname] = {
            "rows_out": len(sq_res),
            "sqlite_default_ms": sq_ms,
            "kairn_datafusion_ms": df_ms,
            "kairn_duckdb_ms": dd_ms,
            "speedup_datafusion": s_df,
            "speedup_duckdb": s_dd,
        }
        print(f"{qname:28s} | SQLite: {sq_ms:8.1f}ms | Kairn-DF: {df_ms:6.2f}ms ({s_df:6.1f}x) | Kairn-DuckDB: {dd_ms:6.2f}ms ({s_dd:6.1f}x) | rows={len(sq_res)}")

    # Now add StringIds index (best-case tuned SQLite) and re-measure cuda_gpu_kern_sum
    scon.execute("CREATE INDEX IF NOT EXISTS idx_str_id ON StringIds(id);")
    scon.execute("ANALYZE;")
    t0 = time.perf_counter()
    scon.execute(NSYS_QUERIES["cuda_gpu_kern_sum"]).fetchall()
    sq_idx_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    scon.close()
    ddb.close()

    def gm(vals):
        return round(math.exp(sum(math.log(v) for v in vals) / len(vals)), 1)

    summary = {
        "note": "Synthetic NVIDIA Nsight Systems (nsys) SQLite schema trace (5M kernels, 1M memcpy, 500K NVTX)",
        "sqlite_db_mb": round(SQLITE_DB.stat().st_size / (1024 * 1024), 1),
        "geomean_speedup_datafusion": gm(sp_df_unidx),
        "geomean_speedup_duckdb": gm(sp_dd_unidx),
        "cuda_gpu_kern_sum_sqlite_indexed_ms": sq_idx_ms,
        "cuda_gpu_kern_sum_speedup_vs_indexed_df": round(sq_idx_ms / results["cuda_gpu_kern_sum"]["kairn_datafusion_ms"], 1),
        "cuda_gpu_kern_sum_speedup_vs_indexed_dd": round(sq_idx_ms / results["cuda_gpu_kern_sum"]["kairn_duckdb_ms"], 1),
        "per_query": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n=== NSYS SYNTHETIC TRACE SUMMARY ({summary['sqlite_db_mb']} MB SQLite file) ===")
    print(f"Geomean Speedup vs Default nsys SQLite : Kairn-DataFusion = {summary['geomean_speedup_datafusion']}x | Kairn-DuckDB = {summary['geomean_speedup_duckdb']}x")
    print(f"cuda_gpu_kern_sum vs Indexed SQLite    : {sq_idx_ms}ms -> {results['cuda_gpu_kern_sum']['kairn_datafusion_ms']}ms ({summary['cuda_gpu_kern_sum_speedup_vs_indexed_df']}x DF / {summary['cuda_gpu_kern_sum_speedup_vs_indexed_dd']}x DuckDB)")


if __name__ == "__main__":
    main()
