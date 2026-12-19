# Getting Started with KairnSDB

Get KairnSDB running on your machine in under 2 minutes. You keep your existing SQLite database file, schema, and SQL queries—KairnSDB handles zero-ETL columnar mirroring and vectorized execution behind SQLite's C-API.

## 1. Option A: Download Prebuilt Binary (Apple Silicon `macOS arm64`)

Skip compiling — download the **6.4 MB** prebuilt `v0.1.0` bundle containing `libsqlite_ltap.a`, **87 KB** `libkairn_micro.dylib`, **13.5 MB** `libltap_datafusion.dylib`, `libltap_duckdb.dylib`, `libltap_metal_simd.dylib`, all headers, and `python/kairnsdb.py`:

```bash
curl -LO https://github.com/shaginhekvs/kairnsdb/releases/download/v0.1.0/kairnsdb-v0.1.0-macos-arm64.tar.gz
tar -xzf kairnsdb-v0.1.0-macos-arm64.tar.gz
```

## 1. Option B: Clone & Build from Source

```bash
git clone https://github.com/shaginhekvs/kairnsdb.git
cd kairnsdb

# Build C++20 core + DuckDB zero-copy plugin + Metal/SIMD + KairnSDB-Micro (87 KB)
make build

# Run the full C++ test suite + 200-query KairnSDB-Micro differential oracle
make test
```

Optional: build the size-optimized **13.5 MB Rust DataFusion Substrait** plugin:

```bash
make datafusion-lite
```

## 2. Drop-In C++ Usage

Attach KairnSDB to any SQLite WAL database, load any Plane 2 plugin via `dlopen`, and run standard SQLite SQL:

```cpp
#include "ltap_shim.hpp"
#include "ltap_storage.hpp"

int main() {
  using namespace ltap;

  // 1. Allocate Plane 1 isolated MemoryPool (hard 256 MB cap)
  auto store = std::make_shared<LtapStore>(256ULL * 1024 * 1024);
  LtapConnection conn("app.db", store);
  conn.open();
  conn.sync_existing_tables(); // Zero-ETL initial columnar snapshot

  // 2. Load any Plane 2 backend dynamically via dlopen
  //    Swap freely: libltap_datafusion.dylib | libltap_duckdb.dylib | libkairn_micro.dylib
  std::string err;
  conn.load_plugin("./build/libltap_duckdb.dylib", "{}", err);

  // 3. OLTP writes run untouched in SQLite WAL (post-WAL CDC mirrors automatically)
  conn.exec("INSERT INTO events VALUES (1000001, 7, 42.50, 'click');");

  // 4. Analytical SQL automatically routes to Plane 2 with ZERO WAL read-marks!
  auto stmt = conn.prepare(
      "SELECT category, SUM(amount), COUNT(*) "
      "FROM events WHERE amount > 10.0 GROUP BY category ORDER BY 2 DESC;");
  while (stmt->step() == SQLITE_ROW) {
    printf("cat=%lld sum=%.2f cnt=%lld\n",
           stmt->column_int64(0), stmt->column_double(1), stmt->column_int64(2));
  }
  conn.close();
}
```

## 3. Choose Your Execution Tier

| Use Case | Recommended Plugin | Stripped Size | Peak RSS |
| :--- | :--- | :---: | :---: |
| **Desktop / Server Full SQL (Default)** | `libltap_datafusion` (Substrait) | 13.5 MB | ~434 MB |
| **C++ Zero-Copy Arrow Scan** | `libltap_duckdb` (`kairn_arrow_scan`) | 55.7 MB | ~438 MB |
| **Raspberry Pi / Edge (≤512 MB RAM)** | `libkairn_micro` (+ lazy `DataFusion-Lite`) | **87 KB** | **44.2 MB** |
| **Apple Silicon Large Numeric Scans** | `libltap_metal_simd` (Persistent UMA) | <100 KB | Shared UMA |

## Next Steps

- Follow step-by-step recipes in **[Guides](guides.md)** (swapping backends, `nsys` GPU trace acceleration, Raspberry Pi deployment, writing a custom plugin).
- Explore the internals in **[Architecture](architecture.md)** and **[GPU & Accelerator Execution](gpu_execution.md)**.
