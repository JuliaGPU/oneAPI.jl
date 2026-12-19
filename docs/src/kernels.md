# Kernel Programming

For maximum performance or custom operations not covered by high-level array abstractions, you can write custom kernels in Julia that execute on the GPU.

## The `@oneapi` Macro

The `@oneapi` macro is used to launch a kernel on the device. It takes configuration arguments like the number of items (threads) and groups (blocks).

```julia
using oneAPI

function kernel(a, b)
    i = get_global_id()
    if i <= length(a)
        @inbounds a[i] += b[i]
    end
    return
end

a = oneArray(rand(Float32, 100))
b = oneArray(rand(Float32, 100))

# Launch configuration
items = 100
groups = 1

@oneapi items=items groups=groups kernel(a, b)
```

## KernelAbstractions.jl

For portable kernel programming, it is highly recommended to use [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl). This allows you to write kernels that work on CPU, CUDA, ROCm, and oneAPI.

```julia
using KernelAbstractions, oneAPI

@kernel function my_kernel!(a, b)
    i = @index(Global, Linear)
    @inbounds a[i] += b[i]
end

# Get the backend
backend = get_backend(a)

# Instantiate the kernel
k = my_kernel!(backend)

# Launch with configuration
k(a, b; ndrange=length(a))
```

## Device Intrinsics

Inside a kernel, you can use various intrinsics to interact with the hardware:
- `get_global_id()`: Get the global thread ID.
- `get_local_id()`: Get the local thread ID within a workgroup.
- `get_group_id()`: Get the workgroup ID.
- `barrier(flags)`: Synchronize threads within a workgroup.

These are provided by [SPIRVIntrinsics.jl](https://github.com/JuliaGPU/SPIRVIntrinsics.jl)
and correspond to the standard OpenCL built-in functions. Note that the indices they return
are 1-based, so they can be used to index Julia arrays directly. See
[Device Intrinsics](device.md) for the full list.


## Dynamic Memory Allocation

Kernels can allocate Julia objects, such as a `Ref` passed to a `@noinline` function or a
boxed value in an `Any` field. Objects that survive optimization are stored in the private
memory of the work-item that allocates them, and only live as long as the kernel: they must
not be shared with other work-items or retained across kernel launches.

An object allocated in a loop reuses its storage in every iteration. When an object may
outlive the loop iteration or recursive call that allocates it, for example because a loop
carries it into the next iteration, the kernel is rejected when it is compiled:

```
ERROR: InvalidIRError: compiling MethodInstance for kernel(...) resulted in invalid LLVM IR
Reason: unsupported allocation of an object that may outlive the loop iteration that allocates it
```

This analysis is conservative: storing a reference to an object in another object also
counts as letting it escape the iteration.

Objects that survive optimization increase the kernel's use of private memory, which can
reduce performance.


## Large Arguments

Kernel arguments are passed by value, and Level Zero limits their total size to the
device's `oneL0.module_properties(device()).maxArgumentsSize`, 2048 bytes on current Intel
GPUs. When a kernel's arguments exceed it, as few of them as needed, preferably the
largest, are passed through memory instead: each launch passes a pointer to a copy of the
value in device memory, from which the kernel reads it. The kernel sees the same values
either way. Copies are cached by content, so launching a kernel again with the same value
doesn't copy it again; copying a new value waits for the task's queue to finish its work on
discrete GPUs. Kernels whose arguments fit are not affected. If the arguments don't fit
even then, e.g. with many small ones, compiling the kernel throws an `ArgumentError` that
lists their sizes.

The kernel reads such a value where it is, also when it indexes the value dynamically or,
on Julia 1.12 and later, passes it to a function that isn't inlined. Where it can't, e.g.
when it uses the address of the value as a `Ptr`, or passes the value to a function that
isn't inlined on Julia 1.10 and 1.11, each work-item copies the value to private memory
when the kernel starts. That counts against the scratch space a kernel can use; a kernel
that needs more than the device supports fails to build with "total scratch space exceeds
HW supported limit".


## Exceptions

A work-item that throws an exception, e.g. on an out-of-bounds access, exits without
completing its work. The other work-items keep running. The exception is reported as a
`KernelException` when the stream the kernel was launched on is synchronized, e.g. by
`synchronize()` or by copying an array to the host:

```julia
julia> function kernel(a)
           a[get_global_id() + 1] = 1
           return
       end

julia> a = oneArray{Int}(undef, 1);

julia> @oneapi kernel(a)

julia> synchronize()
ERROR: KernelException: A BoundsError was thrown by work-item 1×1×1 in work-group 1×1×1 on Intel(R) Arc(TM) A770 Graphics: Out-of-bounds array access
For more details, run Julia with `-g2`, or launch the kernel with `@oneapi debug_level=2`.
```

The amount of detail depends on the debug level the kernel is compiled with, which defaults
to Julia's `-g` level. At level 0 only the fact that an exception was thrown, and by which
work-item, is reported; at level 1 (the default) also its type and reason; at level 2 also a
backtrace. Only one exception is reported per synchronization. If the task that
launched the kernel finishes without synchronizing, the exception is reported by the next
`synchronize()` of another task, unless something waited for the kernel's results first.
Exceptions in kernels launched on an explicitly created `ZeCommandQueue` are not reported.

