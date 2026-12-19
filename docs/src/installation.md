# Installation

## Requirements

oneAPI.jl requires:
- **Julia**: 1.10 or higher
- **OS**: Linux, or Windows on x86-64
- **Hardware**: Intel Gen9 graphics or newer. On Linux, Intel Arc GPUs (A580, A750, A770, etc) require **Linux 6.2+**.

### Windows

On x86-64 Windows, oneAPI.jl uses the oneAPI implementation and Level Zero loader that
come with the Intel graphics driver, so you need a recent one. The oneAPI toolkit is not
needed: oneMKL and the SYCL runtime are downloaded with oneAPI.jl, like on Linux. The oldest
Windows driver tested successfully is 32.0.101.9261 (Level Zero build 40674), on an Arc
A770; older drivers trigger a warning because some kernels may fail to compile. Updated
drivers for Intel Arc GPUs are available from [Intel's download
page](https://www.intel.com/content/www/us/en/download/785597/intel-arc-graphics-windows.html).
Native Windows is tested on a GPU manually; CI does not cover it.

oneAPI.jl also works under WSL2, where it uses the same binaries as on Linux. No additional
Linux GPU driver packages or custom kernel are required: the Intel graphics driver on the
Windows host provides GPU access, which needs a current WSL2 with GPU support (`/dev/dxg`
present in the distribution). WDDM memory-manager aborts have been reported under WSL2
([intel/compute-runtime#1032](https://github.com/intel/compute-runtime/issues/1032),
[#1060](https://github.com/intel/compute-runtime/issues/1060)), so prefer native Windows.

## Installing oneAPI.jl

You can install oneAPI.jl using the Julia package manager:

```julia
pkg> add oneAPI
```

This will automatically download the necessary binary dependencies, including:
- `oneAPI loader` (on Linux)
- `SPIR-V tools`
- `oneMKL` and the SYCL runtime
- `Intel Compute Runtime` (on Linux)

## Verifying Installation

After installation, you can verify that oneAPI.jl is working correctly and detecting your hardware:

```julia
julia> using oneAPI
julia> oneAPI.versioninfo()
```

The output should list the binary dependencies, toolchain versions, available drivers, and devices.

## Troubleshooting Drivers

If no drivers or devices are detected, ensure that you have the correct Intel graphics drivers installed for your system.
- On Linux, check if `libze_intel_gpu.so` or similar libraries are available.
- On Windows, ensure you have a recent Intel graphics driver installed.
- Under WSL2, ensure the Windows host has a recent Intel graphics driver, and that `/dev/dxg` exists in the WSL2 distribution.

You can explicitly select drivers and devices if multiple are available:

```julia
julia> drivers()
julia> devices()
julia> device!(1) # Select the first available device
```

## Intel LTS Driver Stack

Large deployments (for example Aurora) run Intel's long-term-servicing branch of the
Compute Runtime rather than a rolling release. That branch needs a number of workarounds,
which oneAPI.jl provides behind an opt-in switch:

```bash
export ONEAPI_LTS=1
```

Among other things this compiles kernels with the Khronos SPIR-V translator instead of
LLVM's SPIR-V back-end. See [Intel LTS Driver Stack](lts.md) for what else changes and what
it costs. The switch does not install an LTS driver — combine it with the system-library
configuration below.

## Precompilation

When a GPU can be used while oneAPI.jl is precompiled, the precompilation workload also
allocates memory and launches kernels on it, so that doing so for the first time in a
session doesn't have to compile host code. Without a usable GPU, e.g. on a login node,
precompilation leaves that out. To leave it out regardless, disable the `precompile`
preference before oneAPI.jl is loaded (loading it may precompile it), e.g. in
`LocalPreferences.toml`:

```toml
[oneAPI]
precompile = false
```

or with Preferences.jl, by oneAPI.jl's UUID:

```julia
using Preferences, UUIDs
set_preferences!(UUID("8f75cd03-7ff8-4ecb-9b8f-daf728133b1b"), "precompile" => false)
```

The `direct_submission` preference, which lowers the latency of launching kernels with some
kernel drivers at a cost to other processes using the GPU, is described in the
[Performance Guide](usage/performance.md#Launch-Latency-and-Direct-Submission).

## Using System Libraries (Advanced)

!!! warning
    Using system libraries instead of the provided artifacts is **not recommended** for most users. Only use this approach if you have specialized requirements or custom Intel binaries.

On Linux, oneAPI.jl uses pre-built binary artifacts (JLLs) for the Intel Compute Runtime, oneAPI loader, and related libraries by default. (On Windows, these come with the Intel graphics driver, and this section does not apply.) However, you may need to use system-installed libraries in certain situations:

- Custom or newer Intel graphics drivers
- Specialized hardware configurations
- Development or debugging of the runtime stack
- Systems where the artifacts are incompatible

### Configuration Script

oneAPI.jl provides a helper script to discover and configure system libraries. From the Julia REPL:

```julia
julia> include(joinpath(pkgdir(oneAPI), "res", "local.jl"))
```

This script will:
1. Search for Intel libraries on your system:
   - Intel Graphics Compiler (IGC): `libigc`, `libiga64`, `libigdfcl`, `libopencl-clang`
   - Graphics Memory Management Library: `libigdgmm`
   - Intel Compute Runtime (NEO): `libze_intel_gpu`, `libigdrcl`
   - oneAPI Level Zero Loader: `libze_loader`, `libze_validation_layer`

2. Generate preferences in `LocalPreferences.toml` that override the artifact paths

### Manual Configuration

You can also manually set preferences to use specific library paths. Create or edit `LocalPreferences.toml` in your project or global environment:

```toml
[NEO_jll]
libze_intel_gpu_path = "/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"
libigdrcl_path = "/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so"

[libigc_jll]
libigc_path = "/usr/lib/x86_64-linux-gnu/libigc.so"
libigdfcl_path = "/usr/lib/x86_64-linux-gnu/libigdfcl.so"

[gmmlib_jll]
libigdgmm_path = "/usr/lib/x86_64-linux-gnu/libigdgmm.so"

[oneAPI_Level_Zero_Loader_jll]
libze_loader_path = "/usr/lib/x86_64-linux-gnu/libze_loader.so"
```

### Reverting to Artifacts

To revert to the default artifact binaries, simply delete the oneAPI-related entries from `LocalPreferences.toml` (or delete the entire file if it only contains these preferences).

### Common Locations

System libraries are typically installed in:

**Ubuntu/Debian:**
- `/usr/lib/x86_64-linux-gnu/`
- `/usr/lib/x86_64-linux-gnu/intel-opencl/`

**Fedora/RHEL:**
- `/usr/lib64/`
- `/usr/lib64/intel-opencl/`

**Custom Intel oneAPI installation:**
- `/opt/intel/oneapi/compiler/latest/linux/lib/`
- `/opt/intel/oneapi/compiler/latest/linux/lib/x64/`

### Verifying System Library Configuration

After configuring system libraries, restart Julia and verify the configuration:

```julia
julia> using oneAPI
julia> oneAPI.versioninfo()
```

Check that the reported library paths match your system libraries. If issues arise, examine the `LocalPreferences.toml` file and ensure all paths are correct and the libraries are compatible with each other.

