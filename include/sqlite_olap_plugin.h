#pragma once
#include <stddef.h>
#include <stdint.h>
#include "arrow_c_data.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SQLITE_LTAP_PLUGIN_ABI_VERSION 1u

// Capability flags negotiated via OlapEngineVTable::get_capabilities
#define LTAP_CAP_SUBSTRAIT_V1       (1ULL << 0)
#define LTAP_CAP_SQLITE_SEM_V1      (1ULL << 1)
#define LTAP_CAP_DELETE_VECTOR_PUSH (1ULL << 2)
#define LTAP_CAP_SPILL_TO_DISK      (1ULL << 3)
#define LTAP_CAP_GPU_METAL_UMA      (1ULL << 4)
#define LTAP_CAP_SIMD_NATIVE        (1ULL << 5)
#define LTAP_CAP_SQL_FALLBACK       (1ULL << 6)

// 5-bit SQLite storage-class homogeneity mask per column per segment
#define LTAP_TYPE_NULL  (1u << 0)
#define LTAP_TYPE_INT   (1u << 1)
#define LTAP_TYPE_REAL  (1u << 2)
#define LTAP_TYPE_TEXT  (1u << 3)
#define LTAP_TYPE_BLOB  (1u << 4)

typedef struct {
  uint32_t abi_version;
  const char* engine_name;
  uint64_t capability_flags;
  const char* const* supported_extension_uris;
  size_t num_extension_uris;
} OlapCapabilities;

typedef struct {
  uint64_t snapshot_lsn;        // Monotonic LTAP snapshot watermark
  uint64_t wal_mx_frame;        // SQLite WAL mxFrame at snapshot time
  uint32_t wal_salt1;
  uint32_t wal_salt2;
  const char* manifest_json;    // Optional serialized segment manifest
  void* table_provider_ctx;     // Opaque context. Only pass to open_table_stream.
  // Opens a zero-copy ArrowArrayStream for the given table at snapshot_lsn
  // with obsolete versions removed. Each open creates an independent cursor.
  // The first get_next binds a single consumer. Quiesce callers before release.
  int (*open_table_stream)(void* ctx, const char* table_name,
                           uint64_t snapshot_lsn,
                           struct ArrowArrayStream* out_stream);
} SnapshotToken;

typedef struct {
  OlapCapabilities (*get_capabilities)(void* engine);

  // Compile a serialized Substrait protobuf plan into an opaque engine plan handle.
  // Returns 0 on success, non-zero on error (err_msg allocated via malloc or static; caller frees if free_err_msg != NULL).
  int (*compile_substrait)(void* engine,
                           const uint8_t* substrait_pb,
                           size_t len,
                           void** out_plan,
                           char** err_msg);

  // Optional direct SQL execution entrypoint (used for secondary engines or when
  // Substrait translation is bypassed for capability testing). May be NULL.
  int (*compile_sql)(void* engine,
                     const char* sql,
                     void** out_plan,
                     char** err_msg);

  // Execute a compiled plan against a consistent LTAP SnapshotToken, yielding
  // zero-copy Arrow batches via out_stream.
  int (*execute)(void* engine,
                 void* plan,
                 const SnapshotToken* snap,
                 struct ArrowArrayStream* out_stream,
                 char** err_msg);

  // Cooperative cancellation wired to shimmed sqlite3_interrupt(db).
  void (*cancel)(void* engine, void* plan);

  void (*destroy_plan)(void* engine, void* plan);
  void (*free_error)(void* engine, char* err_msg);
  void (*destroy_engine)(void* engine);
} OlapEngineVTable;

// Every dlopen-able plugin exports this exact C symbol:
//   int sqlite_ltap_plugin_init(const char* config_json, void** out_engine, OlapEngineVTable* out_vtable);
typedef int (*sqlite_ltap_plugin_init_fn)(const char* config_json,
                                          void** out_engine,
                                          OlapEngineVTable* out_vtable);

#ifdef __cplusplus
}
#endif
