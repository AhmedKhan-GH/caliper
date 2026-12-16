---
kind: procedure
---

# Host Services

An embedding program accesses the same host-neutral services that instruments receive through `caliper_core_get_service(core, id)`. No ImGui, Metal, Vulkan, LibTorch, or DuckDB headers cross this boundary. Services exchange data through C structs, `CaliperTensor`, and Arrow C streams (`ArrowArrayStream`).

## Service Lookup and Lifetime

`caliper_core_get_service(core, id)` returns a process-static C function table for any known service ID. It returns `NULL` for an unknown ID or a `NULL` core. The table stays valid from `caliper_core_create()` until `caliper_core_shutdown()`.

The `caliper-embed` package installs all service headers under `include/caliper-embed/caliper/services/`, beside `caliper/tensor.h` and `caliper/arrow_c.h`. Include the header for each service you use and cast the returned pointer to its struct type.

| Service ID | Header and Struct | Thread Rule | Purpose |
|---|---|---|---|
| `caliper.metrics.v1` | `services/metrics_v1.h` (`CaliperMetricsV1`) | Any thread | Write runs, scalars, histograms, images, and hyperparameters to `metrics.duckdb`. |
| `caliper.metrics.v1_1` | `services/metrics_v1_1.h` (`CaliperMetricsV1_1`) | Non-frame threads | Extends `metrics.v1` with read-only SQL `query()` returning `ArrowArrayStream`. |
| `caliper.jobs.v1` | `services/jobs_v1.h` (`CaliperJobsV1`) | Any thread | Submit background worker jobs with progress reporting and cooperative cancel. |
| `caliper.artifacts.v1` | `services/artifacts_v1.h` (`CaliperArtifactsV1`) | Any thread | Store content-addressed blobs by SHA-256 and resolve paths (`path_of` uses a thread-local buffer). |
| `caliper.data.v1` | `services/data_v1.h` (`CaliperDataV1`) | Any thread | Run SQL over `data.duckdb`, register CSV or Parquet datasets, and stream Arrow results. |
| `caliper.device.v1` | `services/device_v1.h` (`CaliperDeviceV1`) | Any thread | Query the negotiated compute device kind, ordinal, name, and free-memory hint. |
| `caliper.log.v1` | `services/log_v1.h` (`CaliperLogV1`) | Any thread | Emit reentrant log lines (routed to `CaliperCoreDesc.log_fn` with `[instrument] ` prefix). |
| `caliper.feed.v1` | `services/feed_v1.h` (`CaliperFeedV1`) | Any thread | Read hardware telemetry at a nominal 10 Hz on macOS, Windows, and Linux. The available channels depend on the machine. |
| `caliper.tensor_bridge.v1`, `v1_1`, `v1_2` | `services/tensor_bridge_v1*.h` | Frame thread only | Upload tensors to GPU textures or import `MTLBuffer` and Vulkan allocations. |
| `caliper.ui.v1`, `v1_1` | `services/ui_v1*.h` | Frame thread only | Expose ImGui and ImPlot contexts for instruments. |

Do not call SQL or DuckDB store methods on the frame thread, because store I/O can stall UI frames. Call `metrics`, `data`, and `artifacts` services from worker or background UI threads. See the [Service Catalog](../instruments/services/service-catalog.md) for every function signature.

## Background Jobs and Live Metrics

Combine `caliper.jobs.v1`, `caliper.metrics.v1`, and `caliper.metrics.v1_1` to produce metrics on a core worker thread. Your own thread then queries them through Arrow C streams. This pattern requires no attached canvas and works in headless processes.

```c
#include <caliper/embed.h>
#include <caliper/arrow_c.h>
#include <caliper/services/jobs_v1.h>
#include <caliper/services/metrics_v1.h>
#include <caliper/services/metrics_v1_1.h>
#include <stdio.h>

typedef struct WorkCtx {
    const CaliperMetricsV1* metrics;
    uint64_t run;
} WorkCtx;

static void log_job(void* user, const CaliperJobControl* ctl) {
    WorkCtx* ctx = (WorkCtx*)user;
    for (int i = 0; i < 10; ++i) {
        if (ctl->cancelled(ctl)) return;
        ctx->metrics->scalar(ctx->run, "train/loss", i, 1.0 / (double)(i + 1));
        ctl->progress(ctl, (float)(i + 1) / 10.0f, "logging");
    }
}

int main(void) {
    CaliperCoreDesc desc = { .struct_size = sizeof desc };
    desc.renderer = CALIPER_RENDERER_DEFAULT;
    desc.data_dir = "./embed-service-data";
    CaliperCore* core = caliper_core_create(&desc);
    if (!core) return 1;

    const CaliperMetricsV1* metrics =
        (const CaliperMetricsV1*)caliper_core_get_service(core, CALIPER_METRICS_V1);
    const CaliperMetricsV1_1* reader =
        (const CaliperMetricsV1_1*)caliper_core_get_service(core, CALIPER_METRICS_V1_1);
    const CaliperJobsV1* jobs =
        (const CaliperJobsV1*)caliper_core_get_service(core, CALIPER_JOBS_V1);

    uint64_t run = metrics->begin_run("embed-demo", "run-1");
    WorkCtx ctx = { metrics, run };
    uint64_t job = jobs->submit("log-scalars", log_job, &ctx);
    while (jobs->is_running(job)) { }
    metrics->end_run(run);

    char sql[128];
    snprintf(sql, sizeof sql, "SELECT COUNT(*) FROM scalars WHERE run = %llu",
             (unsigned long long)run);
    struct ArrowArrayStream stream = {0};
    if (reader->query(sql, &stream)) {
        struct ArrowSchema schema = {0};
        if (stream.get_schema(&stream, &schema) == 0 && schema.release) {
            schema.release(&schema);
        }
        struct ArrowArray batch = {0};
        while (stream.get_next(&stream, &batch) == 0 && batch.release) {
            const struct ArrowArray* col = batch.children[0];
            const int64_t* vals = (const int64_t*)col->buffers[1];
            printf("logged scalars: %lld\n", (long long)vals[col->offset]);
            batch.release(&batch);
        }
        stream.release(&stream);
    }

    caliper_core_shutdown(core);
    return 0;
}
```

`caliper.metrics.v1_1` enforces read-only SQL and rejects statements other than one `SELECT` (or read-only DuckDB introspection `PRAGMA`). On refusal, `query()` returns `false`, leaves `*out` untouched, and records the reason in `reader->last_error()`.

Always release both the `ArrowSchema` and every non-empty `ArrowArray`, then call `stream.release(&stream)` once.

## Artifacts, Data, Device, and Logs

Every other any-thread service follows the same lookup pattern:

- **Content-addressed artifacts (`caliper.artifacts.v1`).** Call `put(name, bytes, len, run, out_digest)` to store bytes under their 64-character SHA-256 hex digest inside `<data_dir>/`. Duplicate bytes share one file. Call `path_of(digest_or_name)` to locate the file on disk. Copy the returned path before your next `artifacts` call on that thread.
- **Analytical SQL store (`caliper.data.v1`).** Call `register_dataset(name, path)` to bind a Parquet or CSV file to a SQL identifier. Call `query(sql, &stream)` or `open_dataset(name, &stream)` to drain Arrow batches.
- **Compute device (`caliper.device.v1`).** Call `kind()`, `index()`, `name()`, and `free_memory_hint()` to inspect the Metal, CUDA, or CPU device. You need no ML library link.
- **Structured log service (`caliper.log.v1`).** When `CaliperCoreDesc.log_fn` is set, calls to `log->log(level, msg)` reach `log_fn` tagged with `[instrument] ` instead of `stderr`.

When `CaliperCoreDesc.data_dir` is set, `metrics.duckdb`, `data.duckdb`, and artifacts all reside under that directory for the lifetime of the core. `caliper_core_shutdown()` joins all active jobs first, then closes every DuckDB store cleanly before it returns.
