# Device Intrinsics

Most device intrinsics come from [SPIRVIntrinsics.jl](https://github.com/JuliaGPU/SPIRVIntrinsics.jl).
oneAPI.jl also provides [sub-group matrix multiply-accumulate](@ref subgroup-matrix).

## Indexing

These functions allow you to determine the current thread's position in the execution grid.

- `get_global_id(dim=1)`: Global index of the work item.
- `get_local_id(dim=1)`: Local index of the work item within the workgroup.
- `get_group_id(dim=1)`: Index of the workgroup.
- `get_global_size(dim=1)`: Global size of the ND-range.
- `get_local_size(dim=1)`: Size of the workgroup.
- `get_num_groups(dim=1)`: Number of workgroups.

Unlike their OpenCL counterparts, both the dimension argument and the returned indices are
1-based, so the result can be used to index a Julia array directly.

## Synchronization

- `barrier(flags)`: Synchronizes all work items in a workgroup. The `flags` argument selects
  which memory operations are fenced: `oneAPI.LOCAL_MEM_FENCE`, `oneAPI.GLOBAL_MEM_FENCE`, or
  their bitwise or. There is no default; a value must be passed.

## Atomics

Atomic operations are supported for thread-safe updates to memory.

- `atomic_add!(ptr, val)`
- `atomic_sub!(ptr, val)`
- `atomic_inc!(ptr)`
- `atomic_dec!(ptr)`
- `atomic_min!(ptr, val)`
- `atomic_max!(ptr, val)`
- `atomic_and!(ptr, val)`
- `atomic_or!(ptr, val)`
- `atomic_xor!(ptr, val)`
- `atomic_cmpxchg!(ptr, cmp, val)`

Supported types for atomics generally include `Int32`, `Int64`, `UInt32`, `UInt64`, `Float32`, and `Float64`.

## Math Functions

Standard math functions from Julia's `Base` are supported within kernels (e.g., `sin`, `cos`, `exp`, `sqrt`).

## [Experimental sub-group matrix multiply-accumulate](@id subgroup-matrix)

On Intel Data Center GPU Max, a sub-group can use the matrix engines (XMX) to compute
`C + A * B` in one instruction. The supported shape `(M, N, K) = (8, 16, 16)` takes an
8×16 `Float16` matrix A, a 16×16 `Float16` matrix B and an 8×16 `Float32` matrix C.
Kernels handle larger products by splitting them into these shapes.

Query `oneAPI.subgroup_matrix_shapes(device(), Float16, Float32)` on the host. If it
returns `()`, use another implementation. Otherwise, request the instruction's width N
with `@oneapi sub_group_size=16`. All 16 lanes must execute the call together. Omitting
the width or requesting another width causes a compilation error with the default
extensions. KernelInterface 0.4 fixes the width to the backend's preference, which may
differ from 16.

In `oneAPI.sub_group_f16_f16_matrix_mad_k16(a, b, c)`, lane `l = get_sub_group_local_id()`
(from 1 to 16) supplies and receives column `l` of each matrix.

| Argument | Type | Element `i` of lane `l` |
|:---------|:-----|:------------------------|
| `a` | `NTuple{8, VecElement{Int16}}` | the bits of `A[i, l]` |
| `b` | `NTuple{8, VecElement{Int32}}` | the bits of `B[2i-1, l]` in the low and of `B[2i, l]` in the high 16 bits |
| `c` | `NTuple{8, VecElement{Float32}}` | `C[i, l]` |
| result | `NTuple{8, VecElement{Float32}}` | `(C + A * B)[i, l]` |

The following kernel uses a single sub-group with inputs and output in global memory.

```julia
using oneAPI

function mad_kernel(d, a, b, c)
    l = get_sub_group_local_id()
    av = ntuple(i -> VecElement(reinterpret(Int16, a[i, l])), Val(8))
    bv = ntuple(Val(8)) do i
        lo = reinterpret(UInt16, b[2i - 1, l])
        hi = reinterpret(UInt16, b[2i, l])
        VecElement((UInt32(lo) | UInt32(hi) << 16) % Int32)
    end
    cv = ntuple(i -> VecElement(c[i, l]), Val(8))
    dv = oneAPI.sub_group_f16_f16_matrix_mad_k16(av, bv, cv)
    for i in 1:8
        d[i, l] = dv[i].value
    end
    return
end

A, B, C = rand(Float16, 8, 16), rand(Float16, 16, 16), rand(Float32, 8, 16)
if (8, 16, 16) in oneAPI.subgroup_matrix_shapes(device(), Float16, Float32)
    d = oneArray{Float32}(undef, 8, 16)
    @oneapi items=16 sub_group_size=16 mad_kernel(d, oneArray(A), oneArray(B), oneArray(C))
    D = Array(d)
else
    D = C + Float32.(A) * Float32.(B)
end
```

This operation requires graphics IP 12.60 on Linux, a sub-group width of 16 and
NEO build 33578 or newer. Both the bundled driver and [system libraries](@ref "Using System Libraries (Advanced)")
are supported. Setting `ONEAPI_LTS=1` disables the operation.

The oldest reported working combination is NEO 25.18.33578 with IGC 2.11.37 on a
Max 1550. The shape query checks the driver build but cannot check which compiler
a system installation pairs with it. An incompatible compiler can terminate the
process when building a kernel. Arc GPUs use a different instruction width.
The order and precision of floating-point operations are implementation-defined.

```@docs
oneAPI.subgroup_matrix_shapes
oneAPI.sub_group_f16_f16_matrix_mad_k16
```
