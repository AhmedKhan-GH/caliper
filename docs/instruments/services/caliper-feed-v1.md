# caliper.feed.v1

Service id `caliper.feed.v1` streams live telemetry from the machine that runs Caliper App.
The app owns the telemetry providers and buffers their samples in a ring buffer for each channel. Each sample has a timestamp and a sequence number. The app offers a pull-based read surface. Any thread can call it, and it never blocks. Instruments copy samples into their own tensors on their job threads, so data still flows from tensors to pixels. The Caliper C++ view part callers reach the same surface through `caliper_core_get_service`.

The caller holds its own cursor. Thus the service needs no callbacks across Instrument ABI and keeps no state in the app for each reader.

## Types

<!-- c-api types sdk/include/caliper/services/feed_v1.h CaliperFeedSample CaliperFeedChannelInfo level=3 -->

## Calls

<!-- c-api calls sdk/include/caliper/services/feed_v1.h -->

## Ids

<!-- c-api ids sdk/include/caliper/services/feed_v1.h -->

## Semantics

A **channel** is one named f32 time series. It has an `id` such as `"sys.cpu.util"`, a display name, units and a nominal rate hint. A **sample** is `{ seq, t_ns, value, reserved0 }`. All channels share the same epoch, so a reader can align series on one timeline. With no channels, `caps()` returns `0` and each read returns zero samples. The service never returns fake data. Enumerate the channels dynamically and never assume a fixed set, because other machines vend fewer channels or none.

### Honest-Loss Contract

Each channel keeps a fixed-capacity ring of 4096 samples, and an overflow drops the oldest sample. If a reader falls behind, its `seq` values jump. When `*cursor` points below the oldest buffered sample, the copy resumes at the oldest available sample, so the returned `seq` values skip past `*cursor + 1`. The size of the jump is exactly the number of lost samples, so a loss is visible and never silent. A chart can show the jump as a gap counter. A stale channel with no new samples shows in its timestamps, and the service never interpolates.

### Thread Callability

Every entry point is callable from any thread and never blocks. Instrument job threads and embedder UI threads can read the same surface at the same time. No callbacks cross the contract, so the service has no reentrancy or threading contract and no state for each subscriber. The service has no instrument-registered or external sources, because every channel comes from a host provider.

## Providers

The macOS (Apple Silicon), Windows, and Linux providers register their channels at host start. Every provider reads its signals without elevated rights. Each channel has a nominal rate of 10 Hz.

macOS channels:

| Channel id | Name | Units | Source |
|---|---|---|---|
| `sys.cpu.util` | CPU Utilization | `%` | `host_processor_info` deltas |
| `sys.mem.used` | Memory Used | `%` | `host_statistics64`. This is used memory, not kernel pressure. |
| `sys.thermal.state` | Thermal State | none | `NSProcessInfo` code 0 to 3 for nominal, fair, serious, critical. The contract carries a bare float and the reader labels it. |
| `sys.gpu.util` | GPU Utilization | `%` | IOAccelerator performance statistics |
| `sys.fan.rpm` | Fan Speed | `rpm` | userland AppleSMC |
| `sys.temp.battery` | Battery Temperature | `degC` | userland AppleSMC |
| `sys.power.battery` | Battery Power | `W` | IOPMPowerSource |

The thermal channel always registers. Every other channel registers only when its source reads successfully on the machine.

Windows channels:

| Channel id | Name | Units | Source |
|---|---|---|---|
| `sys.cpu.util` | CPU Utilization | `%` | `GetSystemTimes` deltas |
| `sys.mem.used` | Memory Used | `%` | `GlobalMemoryStatusEx` `dwMemoryLoad` |
| `sys.gpu.util` | GPU Utilization | `%` | NVML, loaded at runtime from the driver `nvml.dll`. Caliper App skips failed ticks, and the loss is visible. |
| `sys.gpu.temp` | GPU Temperature | `degC` | NVML |
| `sys.gpu.power` | GPU Power | `W` | NVML, gated against the device-reported enforced power limit |
| `sys.power.battery` | Battery Power | `W` | `CallNtPowerInformation`. Negative means discharging, as on macOS. Absent on desktops. |

Windows has no unprivileged path to CPU temperature or fan speed, so those channels do not exist there. The NVML channels exist only when an NVIDIA driver is present. The probe fails closed at start, and the app links no NVML library.

### Linux Channels

The Linux provider tests each source separately at host start. It uses the first readable fan input in sorted path order. It uses NVIDIA device index 0 for NVML queries. Each query must succeed before the provider registers its channel. A read failure during a later tick skips the sample for that channel.

| Channel ID | Name | Units | Source |
|---|---|---|---|
| `sys.cpu.util` | CPU Utilization | `%` | Aggregate counter deltas from `/proc/stat` |
| `sys.mem.used` | Memory Used | `%` | `(MemTotal - MemAvailable) / MemTotal` from `/proc/meminfo`, as a percentage |
| `sys.fan.rpm` | Fan Speed | `rpm` | `fan*_input` in `/sys/class/hwmon` |
| `sys.gpu.util` | GPU Utilization | `%` | NVML from `libnvidia-ml.so.1` at runtime |
| `sys.gpu.temp` | GPU Temperature | `degC` | NVML from `libnvidia-ml.so.1` at runtime |
| `sys.gpu.power` | GPU Power | `W` | NVML from `libnvidia-ml.so.1` at runtime |

An unavailable signal is not a channel and never has a faked value. A consumer displays whatever enumerates. On a host with no channels, it says so in one line and draws nothing.

## Instrument Process

The app samples each telemetry channel. A worker in the instrument host copies new samples at the provider cadence. Any instrument thread can read the local ring without a request to the app. Each sample keeps its original sequence number and timestamp. A slow reader can detect a gap with its cursor.
