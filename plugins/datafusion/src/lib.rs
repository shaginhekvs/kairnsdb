use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::sync::{Arc, Mutex};

use arrow::array::{RecordBatch, RecordBatchReader};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use arrow::record_batch::RecordBatchIterator;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use datafusion_substrait::substrait::proto::Plan as SubstraitPlan;
use prost::Message;
use tokio::runtime::Runtime;

const SQLITE_LTAP_PLUGIN_ABI_VERSION: u32 = 1;
const LTAP_CAP_SUBSTRAIT_V1: u64 = 1 << 0;
const LTAP_CAP_SQLITE_SEM_V1: u64 = 1 << 1;
const LTAP_CAP_SPILL_TO_DISK: u64 = 1 << 3;
const LTAP_CAP_SQL_FALLBACK: u64 = 1 << 6;

#[repr(C)]
pub struct OlapCapabilities {
    pub abi_version: u32,
    pub engine_name: *const c_char,
    pub capability_flags: u64,
    pub supported_extension_uris: *const *const c_char,
    pub num_extension_uris: usize,
}

#[repr(C)]
pub struct SnapshotToken {
    pub snapshot_lsn: u64,
    pub wal_mx_frame: u64,
    pub wal_salt1: u32,
    pub wal_salt2: u32,
    pub manifest_json: *const c_char,
    pub table_provider_ctx: *mut c_void,
    pub open_table_stream: Option<
        unsafe extern "C" fn(
            ctx: *mut c_void,
            table_name: *const c_char,
            snapshot_lsn: u64,
            out_stream: *mut FFI_ArrowArrayStream,
        ) -> c_int,
    >,
}

#[repr(C)]
pub struct OlapEngineVTable {
    pub get_capabilities: Option<unsafe extern "C" fn(*mut c_void) -> OlapCapabilities>,
    pub compile_substrait: Option<
        unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut *mut c_void, *mut *mut c_char) -> c_int,
    >,
    pub compile_sql: Option<
        unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void, *mut *mut c_char) -> c_int,
    >,
    pub execute: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *mut c_void,
            *const SnapshotToken,
            *mut FFI_ArrowArrayStream,
            *mut *mut c_char,
        ) -> c_int,
    >,
    pub cancel: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub destroy_plan: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub free_error: Option<unsafe extern "C" fn(*mut c_void, *mut c_char)>,
    pub destroy_engine: Option<unsafe extern "C" fn(*mut c_void)>,
}

struct SnapshotCache {
    provider_ctx: usize,
    snapshot_lsn: u64,
    ctx: SessionContext,
    registered: HashSet<String>,
    plans: HashMap<String, LogicalPlan>,
}

struct DataFusionEngine {
    rt: Runtime,
    cache: Mutex<Option<SnapshotCache>>,
}

/// Convert Utf8/LargeUtf8 columns to Utf8View (StringView) for inline <=12-byte SIMD string ops.
fn upgrade_to_string_view(
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
) -> (SchemaRef, Vec<RecordBatch>) {
    let has_utf8 = schema
        .fields()
        .iter()
        .any(|f| matches!(f.data_type(), DataType::Utf8 | DataType::LargeUtf8));
    if !has_utf8 {
        return (schema, batches);
    }
    let new_fields: Vec<Arc<Field>> = schema
        .fields()
        .iter()
        .map(|f| {
            if matches!(f.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
                Arc::new(Field::new(f.name(), DataType::Utf8View, f.is_nullable()))
            } else {
                f.clone()
            }
        })
        .collect();
    let new_schema = Arc::new(Schema::new(new_fields));
    let mut out = Vec::with_capacity(batches.len());
    for batch in batches {
        let mut cols = Vec::with_capacity(batch.num_columns());
        let mut ok = true;
        for (i, col) in batch.columns().iter().enumerate() {
            let target = new_schema.field(i).data_type();
            if col.data_type() == target {
                cols.push(col.clone());
            } else if let Ok(casted) = cast(col, target) {
                cols.push(casted);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            if let Ok(nb) = RecordBatch::try_new(new_schema.clone(), cols) {
                out.push(nb);
            }
        }
    }
    (new_schema, out)
}

/// Cast any Utf8View output columns back to standard Arrow Utf8 for C-ABI consumers.
fn downgrade_output_string_views(
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
) -> (SchemaRef, Vec<RecordBatch>) {
    let has_view = schema
        .fields()
        .iter()
        .any(|f| matches!(f.data_type(), DataType::Utf8View));
    if !has_view {
        return (schema, batches);
    }
    let new_fields: Vec<Arc<Field>> = schema
        .fields()
        .iter()
        .map(|f| {
            if matches!(f.data_type(), DataType::Utf8View) {
                Arc::new(Field::new(f.name(), DataType::Utf8, f.is_nullable()))
            } else {
                f.clone()
            }
        })
        .collect();
    let new_schema = Arc::new(Schema::new(new_fields));
    let mut out = Vec::with_capacity(batches.len());
    for batch in batches {
        let mut cols = Vec::with_capacity(batch.num_columns());
        for (i, col) in batch.columns().iter().enumerate() {
            let target = new_schema.field(i).data_type();
            if col.data_type() == target {
                cols.push(col.clone());
            } else if let Ok(casted) = cast(col, target) {
                cols.push(casted);
            } else {
                cols.push(col.clone());
            }
        }
        if let Ok(nb) = RecordBatch::try_new(new_schema.clone(), cols) {
            out.push(nb);
        }
    }
    (new_schema, out)
}

/// Partition RecordBatches across CPU cores using zero-copy Arrow slices for parallel execution.
fn partition_batches(batches: Vec<RecordBatch>, num_parts: usize) -> Vec<Vec<RecordBatch>> {
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    if total_rows < 8192 || num_parts <= 1 {
        return vec![batches];
    }
    let target_chunk = (total_rows + num_parts - 1) / num_parts;
    let mut parts: Vec<Vec<RecordBatch>> = vec![Vec::new(); num_parts];
    let mut p_idx = 0usize;
    let mut p_rows = 0usize;
    for batch in batches {
        let mut offset = 0usize;
        let len = batch.num_rows();
        while offset < len {
            let take = (len - offset).min(target_chunk.saturating_sub(p_rows).max(1));
            parts[p_idx].push(batch.slice(offset, take));
            offset += take;
            p_rows += take;
            if p_rows >= target_chunk && p_idx + 1 < num_parts {
                p_idx += 1;
                p_rows = 0;
            }
        }
    }
    parts.retain(|p| !p.is_empty());
    if parts.is_empty() {
        vec![Vec::new()]
    } else {
        parts
    }
}

enum CompiledPlan {
    SubstraitBytes(Vec<u8>, Vec<String>),
    SqlText(String, Vec<String>),
}

static ENGINE_NAME: &[u8] = b"datafusion-substrait-rust\0";

fn extract_tables(sql: &str) -> Vec<String> {
    let toks: Vec<&str> = sql.split_whitespace().collect();
    let mut out = Vec::new();
    for i in 0..toks.len().saturating_sub(1) {
        let u = toks[i].to_uppercase();
        if u == "FROM" || u == "JOIN" {
            let clean = toks[i + 1]
                .trim_matches(|c: char| matches!(c, ',' | ';' | ')' | '"' | '`' | '[' | ']'))
                .to_lowercase();
            if !clean.is_empty() && !clean.starts_with('(') && !out.contains(&clean) {
                out.push(clean);
            }
        }
    }
    out
}

fn make_c_err(msg: &str) -> *mut c_char {
    CString::new(msg).unwrap_or_else(|_| CString::new("err").unwrap()).into_raw()
}

unsafe extern "C" fn df_get_capabilities(_engine: *mut c_void) -> OlapCapabilities {
    OlapCapabilities {
        abi_version: SQLITE_LTAP_PLUGIN_ABI_VERSION,
        engine_name: ENGINE_NAME.as_ptr() as *const c_char,
        capability_flags: LTAP_CAP_SUBSTRAIT_V1
            | LTAP_CAP_SQLITE_SEM_V1
            | LTAP_CAP_SPILL_TO_DISK
            | LTAP_CAP_SQL_FALLBACK,
        supported_extension_uris: std::ptr::null(),
        num_extension_uris: 0,
    }
}

unsafe extern "C" fn df_compile_substrait(
    _engine: *mut c_void,
    pb: *const u8,
    len: usize,
    out_plan: *mut *mut c_void,
    err_msg: *mut *mut c_char,
) -> c_int {
    if pb.is_null() || len == 0 || out_plan.is_null() {
        if !err_msg.is_null() {
            *err_msg = make_c_err("null substrait buffer");
        }
        return -1;
    }
    let slice = std::slice::from_raw_parts(pb, len);
    if SubstraitPlan::decode(slice).is_err() {
        if !err_msg.is_null() {
            *err_msg = make_c_err("invalid substrait protobuf");
        }
        return -1;
    }
    let plan = Box::new(CompiledPlan::SubstraitBytes(slice.to_vec(), Vec::new()));
    *out_plan = Box::into_raw(plan) as *mut c_void;
    0
}

unsafe extern "C" fn df_compile_sql(
    _engine: *mut c_void,
    sql: *const c_char,
    out_plan: *mut *mut c_void,
    err_msg: *mut *mut c_char,
) -> c_int {
    if sql.is_null() || out_plan.is_null() {
        if !err_msg.is_null() {
            *err_msg = make_c_err("null sql");
        }
        return -1;
    }
    let s = CStr::from_ptr(sql).to_string_lossy().into_owned();
    let tables = extract_tables(&s);
    let plan = Box::new(CompiledPlan::SqlText(s, tables));
    *out_plan = Box::into_raw(plan) as *mut c_void;
    0
}

unsafe extern "C" fn df_execute(
    engine_ptr: *mut c_void,
    plan_ptr: *mut c_void,
    snap: *const SnapshotToken,
    out_stream: *mut FFI_ArrowArrayStream,
    err_msg: *mut *mut c_char,
) -> c_int {
    let eng = &*(engine_ptr as *const DataFusionEngine);
    let plan = &*(plan_ptr as *const CompiledPlan);
    let snap_ref = &*snap;

    let open_fn = match snap_ref.open_table_stream {
        Some(f) => f,
        None => {
            if !err_msg.is_null() {
                *err_msg = make_c_err("missing open_table_stream");
            }
            return -1;
        }
    };

    let tables = match plan {
        CompiledPlan::SqlText(_, t) | CompiledPlan::SubstraitBytes(_, t) => t.clone(),
    };

    let provider_key = snap_ref.table_provider_ctx as usize;
    let snap_lsn = snap_ref.snapshot_lsn;
    let n_parts = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);

    let mut guard = match eng.cache.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };

    let needs_reset = match guard.as_ref() {
        Some(c) => c.provider_ctx != provider_key || c.snapshot_lsn != snap_lsn,
        None => true,
    };
    if needs_reset {
        *guard = Some(SnapshotCache {
            provider_ctx: provider_key,
            snapshot_lsn: snap_lsn,
            ctx: SessionContext::new(),
            registered: HashSet::new(),
            plans: HashMap::new(),
        });
    }
    let cache = guard.as_mut().unwrap();

    for tname in &tables {
        if cache.registered.contains(tname) {
            continue;
        }
        let c_name = CString::new(tname.as_str()).unwrap();
        let mut ffi_stream = FFI_ArrowArrayStream::empty();
        let rc = open_fn(
            snap_ref.table_provider_ctx,
            c_name.as_ptr(),
            snap_lsn,
            &mut ffi_stream as *mut FFI_ArrowArrayStream,
        );
        if rc != 0 {
            if !err_msg.is_null() {
                *err_msg = make_c_err(&format!("failed to open stream for {tname}"));
            }
            return -1;
        }
        let reader = match ArrowArrayStreamReader::try_new(ffi_stream) {
            Ok(r) => r,
            Err(e) => {
                if !err_msg.is_null() {
                    *err_msg = make_c_err(&format!("arrow stream error: {e}"));
                }
                return -1;
            }
        };
        let raw_schema: SchemaRef = reader.schema();
        let raw_batches = match reader.collect::<Result<Vec<RecordBatch>, _>>() {
            Ok(batches) => batches,
            Err(e) => {
                if !err_msg.is_null() {
                    *err_msg = make_c_err(&format!("input stream read failed: {e}"));
                }
                return -1;
            }
        };
        let (schema, batches) = upgrade_to_string_view(raw_schema, raw_batches);
        let partitions = partition_batches(batches, n_parts);
        let mem = match MemTable::try_new(schema, partitions) {
            Ok(m) => m,
            Err(e) => {
                if !err_msg.is_null() {
                    *err_msg = make_c_err(&format!("memtable error: {e}"));
                }
                return -1;
            }
        };
        let _ = cache.ctx.register_table(tname.as_str(), Arc::new(mem));
        cache.registered.insert(tname.clone());
    }

    let exec_res: Result<(SchemaRef, Vec<RecordBatch>), String> = eng.rt.block_on(async {
        match plan {
            CompiledPlan::SqlText(sql, _) => {
                let consumed = if let Some(cached_lp) = cache.plans.get(sql) {
                    cached_lp.clone()
                } else {
                    // Compile SQL -> Optimize -> Substrait Protobuf -> DataFusion Substrait Consumer
                    let df = cache.ctx.sql(sql).await.map_err(|e| e.to_string())?;
                    let optimized = cache
                        .ctx
                        .state()
                        .optimize(df.logical_plan())
                        .map_err(|e| e.to_string())?;
                    let sub_plan = to_substrait_plan(&optimized, &cache.ctx)
                        .map_err(|e| e.to_string())?;
                    let lp = from_substrait_plan(&cache.ctx, &sub_plan)
                        .await
                        .map_err(|e| e.to_string())?;
                    cache.plans.insert(sql.clone(), lp.clone());
                    lp
                };
                let out_df = cache
                    .ctx
                    .execute_logical_plan(consumed)
                    .await
                    .map_err(|e| e.to_string())?;
                let schema = Arc::new(out_df.schema().as_arrow().clone());
                let batches = out_df.collect().await.map_err(|e| e.to_string())?;
                Ok((schema, batches))
            }
            CompiledPlan::SubstraitBytes(bytes, _) => {
                let sub_plan = SubstraitPlan::decode(bytes.as_slice()).map_err(|e| e.to_string())?;
                let consumed = from_substrait_plan(&cache.ctx, &sub_plan)
                    .await
                    .map_err(|e| e.to_string())?;
                let out_df = cache
                    .ctx
                    .execute_logical_plan(consumed)
                    .await
                    .map_err(|e| e.to_string())?;
                let schema = Arc::new(out_df.schema().as_arrow().clone());
                let batches = out_df.collect().await.map_err(|e| e.to_string())?;
                Ok((schema, batches))
            }
        }
    });

    match exec_res {
        Ok((raw_schema, raw_batches)) => {
            let (schema, batches) = downgrade_output_string_views(raw_schema, raw_batches);
            let iter = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
            let ffi_out = FFI_ArrowArrayStream::new(Box::new(iter));
            std::ptr::write(out_stream, ffi_out);
            0
        }
        Err(e) => {
            if !err_msg.is_null() {
                *err_msg = make_c_err(&e);
            }
            -1
        }
    }
}

unsafe extern "C" fn df_cancel(_engine: *mut c_void, _plan: *mut c_void) {}
unsafe extern "C" fn df_destroy_plan(_engine: *mut c_void, plan_ptr: *mut c_void) {
    if !plan_ptr.is_null() {
        let _ = Box::from_raw(plan_ptr as *mut CompiledPlan);
    }
}
unsafe extern "C" fn df_free_error(_engine: *mut c_void, err: *mut c_char) {
    if !err.is_null() {
        let _ = CString::from_raw(err);
    }
}
unsafe extern "C" fn df_destroy_engine(engine_ptr: *mut c_void) {
    if !engine_ptr.is_null() {
        let _ = Box::from_raw(engine_ptr as *mut DataFusionEngine);
    }
}

#[no_mangle]
pub unsafe extern "C" fn sqlite_ltap_plugin_init(
    _config_json: *const c_char,
    out_engine: *mut *mut c_void,
    out_vtable: *mut OlapEngineVTable,
) -> c_int {
    let rt = match Runtime::new() {
        Ok(r) => r,
        Err(_) => return -1,
    };
    let eng = Box::new(DataFusionEngine {
        rt,
        cache: Mutex::new(None),
    });
    *out_engine = Box::into_raw(eng) as *mut c_void;
    *out_vtable = OlapEngineVTable {
        get_capabilities: Some(df_get_capabilities),
        compile_substrait: Some(df_compile_substrait),
        compile_sql: Some(df_compile_sql),
        execute: Some(df_execute),
        cancel: Some(df_cancel),
        destroy_plan: Some(df_destroy_plan),
        free_error: Some(df_free_error),
        destroy_engine: Some(df_destroy_engine),
    };
    0
}
