# caliper.device.v1

Service id `caliper.device.v1` gives the compute device that Caliper App negotiates.

## Types

<!-- c-api types sdk/include/caliper/services/device_v1.h CaliperDeviceKind level=0 -->

## Calls

<!-- c-api calls sdk/include/caliper/services/device_v1.h -->

## Ids

<!-- c-api ids sdk/include/caliper/services/device_v1.h -->

## Semantics

Caliper App negotiates the device, and the instrument maps it. The app detects one compute device and vends it through this service. The instrument reads the `kind` and maps it to the device of its own framework. This follows an [architectural rule](../../introduction/architecture.md#design-decisions): the app never links torch or any other ML framework.

On Apple, the app uses Metal only to detect the device. On other systems, the app detects CUDA devices through the CUDA driver library, which it loads at runtime. Thus it links no CUDA toolkit. If there is no NVIDIA driver or no device, the service reports the CPU.

A kind names a memory and compute domain, not a backend. `METAL` does not say "MPS" because it names the Metal memory and compute domain. This domain covers torch-MPS, MLX, and ggml-Metal (see [Excluded Boundary Types](../../development/compatibility-and-epochs.md#excluded-boundary-types)). "MPS" is a torch-specific backend name and must not appear in Instrument ABI. An instrument that uses libtorch maps `CALIPER_DEV_METAL` to `torch::kMPS` itself:

```cpp
torch::Device dev =
    device.kind == CALIPER_DEV_METAL && torch::hasMPS()
        ? torch::Device(torch::kMPS)
        : torch::Device(torch::kCPU);
```

The `torch::hasMPS()` check is necessary. The app reports the memory domain that it detected, but the instrument must confirm that its own framework can use it. If the framework cannot, the instrument falls back to the CPU. The kind is an input to negotiation. It does not promise that every framework supports it.

The `name` string is host-owned and stays valid for the process lifetime. Do not free it, and do not keep it after the app exits. Any function pointer can be null on an older host. The [`caliper::Device`](../cpp-sugar.md#service-wrappers) sugar checks each pointer for null and sets the whole snapshot to CPU when the service is absent. [MNIST Example](../mnist-example.md#device-selection) queries this service to select MPS or CUDA with CPU fallback.

## Instrument Process

The instrument host detects its local compute device and supplies its cached properties. The service header specifies no thread restriction. The device name stays valid until the instrument process exits.
