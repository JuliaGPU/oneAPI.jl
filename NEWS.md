# oneAPI.jl release history

This document lists the noteworthy changes in every oneAPI.jl release since v1.0, newest
first. It is aimed at users; for the complete list of merged pull requests, see the
[GitHub releases](https://github.com/JuliaGPU/oneAPI.jl/releases).

oneAPI.jl follows [semantic versioning](https://semver.org), so intentional breaking
changes are reserved for major releases. Some minor releases nevertheless contain changes
that are technically breaking, such as stricter validation of previously invalid uses,
corrections to unsupported behavior, or changes to support floors; those are labeled
separately below. Patch releases are listed as subsections of the minor release they
belong to.

## v2.13 (unreleased)

oneAPI.jl requires GPUArrays 13, and uses its sparse arrays with `oneVector` storage.

*Technically breaking changes*:

- `oneSparseMatrixCSR`, `oneSparseMatrixCSC` and `oneSparseMatrixCOO` are aliases of immutable
  GPUArrays types. Use these names to construct a matrix from buffers: `typeof(A)` has more
  parameters now, and can't be called with them.
- `A.nnz` and `A.handle` are deprecated in favor of `nnz(A)` and `oneMKL.sparse_matrix_handle(A)`.
  `nnz(A)` returns an `Int`, whatever the index type. Requesting the handle creates it if
  necessary, and throws an error for a matrix without stored entries.
- A matrix constructed from buffers borrows them: `unsafe_free!` frees them, and `copyto!` overwrites
  and resizes them. Copy the matrix before changing its structure if another array uses its buffers.
- Indices must be sorted and unique within each row (CSR) or column (CSC). COO coordinates must be
  unique, and sorted by row and then by column. The constructors don't check this. For other
  coordinates, use `sparse(I, J, V, m, n; fmt=:coo)`.
- The pointer vector of a CSR or CSC matrix must have one more entry than the matrix has rows or
  columns. An empty one, for a matrix without stored entries, is deprecated.
- `sparse(I, J, V, m)` is no longer supported: specify both dimensions, or neither.
- Constructing a matrix from one in the same format, like `oneSparseMatrixCSR(A)` of a CSR matrix,
  returns a copy.
- `adapt(Array, A)` keeps the format of CSR and COO matrices. Use `SparseMatrixCSC(A)` to convert.
- `similar(A, T, (n,))` returns a sparse vector, like SparseArrays, and slices such as `A[:, 1:2]`
  are sparse.
- Kernels receive GPUArrays' sparse types with device buffers, instead of
  `GPUArrays.GPUSparseDeviceMatrix*`.
- `global_queue` returns a `ZeImmediateCommandList` instead of a `ZeCommandQueue`, so it can
  no longer be passed to `@oneapi queue=...`; use `global_stream` there
  ([#844](https://github.com/JuliaGPU/oneAPI.jl/pull/844)).

*New features*:

- Sparse vectors (`oneSparseVector`), and in-place broadcasts, sparse slices, concatenation, `dot`,
  `diag`, `spdiagm` and `exp` of sparse arrays.
- Products with COO matrices, `Diagonal`s, dense matrices on the left, and element types that
  oneMKL does not support.
- Exceptions in kernels are reported with a device stack trace by default, instead of only at
  debug level 2. If the kernel can throw the same exception in several places, the trace lists
  up to four of them, and debug level 2 reports the exact one. Requires GPUCompiler 2.34.

*Bug fixes*:

- On Xe2 and newer GPUs, the memory of collected arrays wasn't released when oneAPI.jl
  reclaimed memory, only once other memory was freed later.
- Products of a transposed CSR matrix, or an untransposed CSC matrix, with a dense matrix used the
  old values after an in-place update.
- Products with a transposed dense matrix, like `A * B'`, and triangular solves with a transposed
  or adjoint `oneSparseMatrixCSR` and multiple right-hand sides could abort the process.
- Triangular solves with the adjoint of a complex `oneSparseMatrixCSR` gave wrong results.
- Sparse products did not wait for pending writes to the matrix by other tasks, and could crash
  when another task discarded the oneMKL handle of the matrix.
- Products with the adjoint of a complex `oneSparseMatrixCSC` temporarily conjugated the dense
  operand in place, which gave wrong results in other tasks that used it.
- The oneMKL sparse wrappers ignored error codes returned by the support library.
- oneMKL calls no longer abort the process on Xe2 and newer GPUs, such as Battlemage and
  Lunar Lake ([#844](https://github.com/JuliaGPU/oneAPI.jl/pull/844)).

## v2.12 (December 2026)

*New features*:

- oneMKL and SYCL are now available on native x86-64 Windows, so WSL2 is no longer needed
  there. Only a recent Intel graphics driver is needed; the oneAPI toolkit is not. WSL2 keeps
  working with the Linux binaries, without additional Linux GPU driver packages or a custom
  kernel, but WDDM memory-manager aborts have been reported there.
- Experimental support for the matrix engines of Data Center GPU Max devices: kernels
  launched with `@oneapi sub_group_size=16` can use sub-group matrix multiply-accumulate
  instructions for `Float16` and `BFloat16` inputs into `Float32` or the input type, and
  `Int8` and `UInt8` inputs into `Int32` (`oneAPI.sub_group_f16_f16_matrix_mad_k16`,
  `oneAPI.sub_group_bf16_bf16_matrix_mad_k16`, `oneAPI.sub_group_i8_i8_matrix_mad_k32` and
  `oneAPI.sub_group_u8_u8_matrix_mad_k32`), where `oneAPI.subgroup_matrix_shapes` reports
  them as supported.
- `@oneapi register_file=:large` compiles a kernel for 256 registers per hardware thread
  instead of 128, on Arc, Data Center GPU Max and newer devices. This avoids register spills
  in kernels with many live values, at the cost of half the threads per execution unit, so
  it can lower the maximum work-group size. `register_file=:auto` lets the driver choose per
  kernel on Data Center GPU Max and newer.
- On native Windows, oneAPI.jl warns when the Intel graphics driver is older than the oldest
  one it is tested with (32.0.101.9261), because kernels may fail to compile with older
  drivers.
- `sparse(I, J, V, [m, n]; fmt=:csc)` builds a `oneSparseMatrixCSC`, `oneSparseMatrixCSR`
  or `oneSparseMatrixCOO` on the device from index and value vectors stored in `oneVector`s,
  combining duplicate entries like `SparseArrays.sparse`.

*Bug fixes*:

- The out-of-place `oneMKL.trsm!` gave wrong results when C was a view with a row stride,
  or, with a zero `beta`, when C was or overlapped B. It no longer uses oneMKL's out-of-place
  solve, which loses the device for `ComplexF32` on Windows.
- Broadcasting over a transposed or adjoint `oneSparseMatrixCSR` or `oneSparseMatrixCSC`,
  including operations that LinearAlgebra implements with a broadcast such as `α * A'` and
  `A' / α`, indexed the matrix element by element. It now runs on the device.
- `droptol!` on oneMKL sparse matrices no longer fails to compile on devices without
  `Float64` support when the tolerance is a `Float64`.

## v2.11 (December 2026)

The first operations of a session are much faster, because the precompilation workload
now runs them on the GPU when one is available. LinearAlgebra's products and BLAS 1
functions go through GPUArrays' BLAS hooks, `eigen` of symmetric and Hermitian matrices
uses oneMKL, and kernels can take arguments larger than the device's limit. Requires
GPUArrays 12.4, GPUCompiler 2.26, GPUToolbox 3.7, KernelInterface 0.4.7 and
SPIRVIntrinsics 1.6.

*Technically breaking changes*:

- `LinearAlgebra.LAPACK.potrf!`, `getrf!` and `sytrf!` on `oneArray`s return the `info`
  value like the standard library, so `cholesky(Hermitian(A))` and `lu(A)` now work
  instead of failing with a scalar-indexing error. `oneMKL.potrf!`, `getrf!` and `sytrf!`
  keep their return values ([#754](https://github.com/JuliaGPU/oneAPI.jl/pull/754)).

*New features*:

- When a GPU is available while precompiling, the precompilation workload also allocates,
  copies and displays arrays, and on Julia 1.12 and later launches kernels. With Julia
  1.13 on an Arc A770, the first array of a session takes 13 ms instead of 2.9 s and the
  first broadcast 170 ms instead of 2.4 s. The `precompile` preference disables this
  ([#753](https://github.com/JuliaGPU/oneAPI.jl/pull/753)). Kernels with a new signature
  compile less host code, and on Julia 1.12 and later the compiler is also precompiled for
  devices without `Float64` support ([#745](https://github.com/JuliaGPU/oneAPI.jl/pull/745),
  [#746](https://github.com/JuliaGPU/oneAPI.jl/pull/746),
  [#752](https://github.com/JuliaGPU/oneAPI.jl/pull/752)).
- Lower host overhead for KernelAbstractions launches, and kernels with 32 or more
  arguments (31 with KernelAbstractions) allocate much less on every launch
  ([#747](https://github.com/JuliaGPU/oneAPI.jl/pull/747),
  [#788](https://github.com/JuliaGPU/oneAPI.jl/pull/788)).
- Dense oneMKL calls return once their work is submitted instead of waiting for the GPU,
  so a 32×32 `gemm!` takes 11 instead of 75 µs back to back on an Arc A770; errors are
  reported as a `SYCLError` by a later oneMKL call or whatever waits for the work. Calls
  that return a value to the host, and most LAPACK factorizations, still wait. This needs
  oneAPI_Support_jll 0.11.1 or later; with 0.11.0, calls keep waiting
  ([#791](https://github.com/JuliaGPU/oneAPI.jl/pull/791)).
- Matrix products, triangular operations and BLAS 1 functions go through GPUArrays' BLAS
  hooks, as in CUDA.jl and AMDGPU.jl, which use oneMKL where it applies and generic
  kernels otherwise ([#779](https://github.com/JuliaGPU/oneAPI.jl/pull/779)).
- `eigen` and `eigvals` (and their in-place versions) of real `Symmetric` and of
  `Hermitian` matrices use oneMKL, except for the variants that select a range of
  eigenvalues ([#776](https://github.com/JuliaGPU/oneAPI.jl/pull/776)).
- Kernels whose arguments exceed the device's limit (2048 bytes on current Intel GPUs)
  pass the largest arguments through device memory
  ([#767](https://github.com/JuliaGPU/oneAPI.jl/pull/767)).
- Bounds-checked kernels are faster: on an Iris Xe, a kernel with 256 checked reads per
  work-item went from 5.6× to 3.1× the time of its `@inbounds` version. `KernelException`
  always names the work-item and work-group that threw
  ([#768](https://github.com/JuliaGPU/oneAPI.jl/pull/768)).
- The opt-in `direct_submission` preference, or `ONEAPI_DIRECT_SUBMISSION=1`, forces the
  driver's direct submission, which lowers the latency of launching a kernel and waiting
  for it on the i915 kernel driver (from about 55 to 12 µs on an Arc A770), at a cost to
  other processes using the GPU ([#793](https://github.com/JuliaGPU/oneAPI.jl/pull/793)).
- KernelInterface's `barrier` accepts memory-fence flags
  ([#775](https://github.com/JuliaGPU/oneAPI.jl/pull/775)), and initializing oneAPI
  without permission to access the GPU explains how to get it
  ([#765](https://github.com/JuliaGPU/oneAPI.jl/pull/765)).

*Bug fixes*:

- Every FFT plan, and so every `fft` call, leaked a oneMKL descriptor and its workspace,
  so loops of transforms ran out of memory, and using a plan after the task that created it
  had finished could crash ([#759](https://github.com/JuliaGPU/oneAPI.jl/pull/759)).
- `ldiv!` with a triangular matrix into an uninitialized output could return NaNs
  ([#761](https://github.com/JuliaGPU/oneAPI.jl/pull/761)).
- `BFloat16` arithmetic in kernels rounded toward zero, and `abs` and negation of
  `BFloat16` values converted to `Float32` gave wrong results, which an updated IGC build
  fixes. Kernels using `Int128` aborted the process on the LTS stack instead of throwing
  an `InvalidIRError` ([#794](https://github.com/JuliaGPU/oneAPI.jl/pull/794)).
- Under `--check-bounds=no`, kernels using local memory, including every reduction, threw
  a `KernelException` ([#800](https://github.com/JuliaGPU/oneAPI.jl/pull/800)).
- On the LTS stack, kernels updating small aggregates such as `ComplexF16` in a loop
  returned wrong values ([#790](https://github.com/JuliaGPU/oneAPI.jl/pull/790)).
- Sysimages that include oneAPI.jl failed to load
  ([#751](https://github.com/JuliaGPU/oneAPI.jl/pull/751)). On Julia 1.12 and 1.13,
  kernels computing integer powers were recompiled in every session, and on Julia 1.10
  and 1.11 `Rational` arithmetic in kernels failed to compile
  ([#781](https://github.com/JuliaGPU/oneAPI.jl/pull/781)).
- With `NEO_jll` pointed at a system driver, child processes such as precompilation
  workers could load the wrong libraries and fail
  ([#789](https://github.com/JuliaGPU/oneAPI.jl/pull/789)).

## v2.10 (October 2026)

Launching kernels and working with small arrays is much cheaper: launches are submitted in
batches, small device arrays are sub-allocated, and on integrated GPUs small uploads no
longer wait for the GPU. Kernels that throw now raise a `KernelException` on the host, and
`oneAPI.@profile` gained an integrated profiler. oneAPI.jl implements KernelInterface and
supports KernelAbstractions 0.10, and reductions, scans, sorting and `findall` now come
from GPUArrays 12.

Requires GPUArrays 12.1, GPUCompiler 2.18, GPUToolbox 3.4, LLVM.jl 10, KernelInterface
0.4 and SPIRVIntrinsics 1.5.1. Bundles NEO 26.35 and oneMKL 2026.1 (oneAPI_Support_jll
0.11).

*Technically breaking changes*:

- KernelAbstractions 0.9 is no longer supported. `oneAPIBackend` implements
  KernelInterface, which KernelAbstractions 0.10 builds on and which can also be used on
  its own ([#653](https://github.com/JuliaGPU/oneAPI.jl/pull/653)).
- Reductions, scans, sorting, `findall` and logical indexing use GPUArrays 12's generic
  implementations, replacing oneAPI.jl's own kernels and its direct dependency on
  AcceleratedKernels ([#665](https://github.com/JuliaGPU/oneAPI.jl/pull/665)).
- Passing an array that isn't aligned for its element type to a kernel, such as a
  `reinterpret` of a view starting at an odd byte, throws an `ArgumentError` instead of
  silently accessing the wrong memory
  ([#733](https://github.com/JuliaGPU/oneAPI.jl/pull/733)).
- `adapt(oneArray, ::SparseMatrixCSC)` returns a `oneSparseMatrixCSC` instead of a dense
  `oneArray` ([#642](https://github.com/JuliaGPU/oneAPI.jl/pull/642)).
- Pointers are passed to kernels as global `LLVMPtr`s, so storing through `pointer(a)` in
  a kernel writes to the array instead of being lost. Kernel arguments typed `::Ptr{T}`
  no longer accept a `ZePtr` ([#711](https://github.com/JuliaGPU/oneAPI.jl/pull/711)).
- Kernels using `BFloat16` only compile on GPUs whose driver accepts `BFloat16` SPIR-V
  (Xe-HPG and newer, except Meteor Lake and the Arrow Lake parts with the same graphics
  IP) ([#701](https://github.com/JuliaGPU/oneAPI.jl/pull/701)).

*New features*:

- Where the driver supports it, kernel launches are submitted in batches, cutting their
  host cost from about 9 to 3-5 µs on an Iris Xe. `oneAPI.flush!` submits pending
  launches, and `ONEAPI_COMMAND_BATCHING=0` disables batching
  ([#693](https://github.com/JuliaGPU/oneAPI.jl/pull/693)).
- Device arrays of up to 1 MiB are sub-allocated from larger blocks, so allocating and
  freeing one takes about 1 µs instead of 120 µs or more on an Iris Xe, and launches slow
  down much less with the number of live arrays. `ONEAPI_MEMORY_POOL=0` disables this
  ([#692](https://github.com/JuliaGPU/oneAPI.jl/pull/692)).
- On integrated GPUs, uploads of up to 1 MiB from an `Array` are usually staged instead of
  waiting for the GPU to finish queued work
  ([#728](https://github.com/JuliaGPU/oneAPI.jl/pull/728)). Outside the LTS stack, freeing
  memory no longer waits for the GPU, which stalled finalizers and could deadlock when that
  work waited on a task on the same thread
  ([#720](https://github.com/JuliaGPU/oneAPI.jl/pull/720)).
- Kernel launches compile less host code for each new signature and allocate less
  ([#635](https://github.com/JuliaGPU/oneAPI.jl/pull/635),
  [#687](https://github.com/JuliaGPU/oneAPI.jl/pull/687),
  [#699](https://github.com/JuliaGPU/oneAPI.jl/pull/699),
  [#705](https://github.com/JuliaGPU/oneAPI.jl/pull/705),
  [#743](https://github.com/JuliaGPU/oneAPI.jl/pull/743)), and kernels launched under
  the `@device_code_*` macros are no longer recompiled on every launch
  ([#659](https://github.com/JuliaGPU/oneAPI.jl/pull/659)).
- Kernels that throw raise a `KernelException` when their stream is synchronized, instead
  of printing a message or failing silently. At `-g2`, or with `@oneapi debug_level=2`, it
  includes a device backtrace. Bounds-checked kernels are faster, as `@gputhrow` no longer
  prints from the device ([#731](https://github.com/JuliaGPU/oneAPI.jl/pull/731)).
- `oneAPI.@profile` shows host-side Level Zero calls and device-side kernels and copies in
  the REPL, including work submitted by oneMKL, using Intel's PTI library (x86_64 Linux
  only). `oneAPI.@bprofile` profiles repeated execution, and `oneAPI.@profile
  external=true` restricts an external profiler such as VTune to the profiled code
  ([#729](https://github.com/JuliaGPU/oneAPI.jl/pull/729),
  [#730](https://github.com/JuliaGPU/oneAPI.jl/pull/730)).
- `synchronize()` waits cooperatively, so other tasks keep running while the GPU works,
  and Level Zero calls no longer hold up garbage collection on other threads
  ([#654](https://github.com/JuliaGPU/oneAPI.jl/pull/654),
  [#704](https://github.com/JuliaGPU/oneAPI.jl/pull/704)).
- `oneArray`s can hold isbits unions such as `Union{Int,Nothing}`
  ([#735](https://github.com/JuliaGPU/oneAPI.jl/pull/735)), and `unsafe_wrap(Array, a)`
  also works for arrays in host memory
  ([#650](https://github.com/JuliaGPU/oneAPI.jl/pull/650)).
- oneMKL's sparse matrices are GPUArrays sparse arrays, so broadcasting, reductions,
  `findnz`, `triu`, `tril`, `kron` and conversions between formats work on the device
  ([#642](https://github.com/JuliaGPU/oneAPI.jl/pull/642)).
- `@oneapi sub_group_size=N` compiles a kernel for a given sub-group size, and
  floating-point atomic additions use native instructions where the device supports them
  ([#653](https://github.com/JuliaGPU/oneAPI.jl/pull/653),
  [#668](https://github.com/JuliaGPU/oneAPI.jl/pull/668)).
- On devices without `Float64` support, such as Arc GPUs, functions that Base computes in
  double precision, such as `ComplexF32` division and `sind`, compile with `Float64`-free
  implementations ([#640](https://github.com/JuliaGPU/oneAPI.jl/pull/640)).
- Passing a CPU `Array` to a kernel throws an `ArgumentError` that says so, instead of a
  long compiler error ([#723](https://github.com/JuliaGPU/oneAPI.jl/pull/723)).
- Support for Julia 1.14 ([#647](https://github.com/JuliaGPU/oneAPI.jl/pull/647)).

*Bug fixes*:

- `sum` and other reductions of arrays in shared or host memory could return 0: reading
  them from the CPU didn't wait for GPU work on them (from any task or queue), and kernels
  could miss a shared array that reused freed memory
  ([#649](https://github.com/JuliaGPU/oneAPI.jl/pull/649),
  [#662](https://github.com/JuliaGPU/oneAPI.jl/pull/662),
  [#686](https://github.com/JuliaGPU/oneAPI.jl/pull/686)).
- oneMKL BLAS calls on views it can't address, such as reversed views, returned wrong
  results or aborted the process ([#724](https://github.com/JuliaGPU/oneAPI.jl/pull/724)).
- Sparse products ignored `Symmetric` and `Hermitian` wrappers, and some sparse products
  with `beta = 0`, including every `oneSparseMatrixCSC * x`, could return NaNs
  ([#702](https://github.com/JuliaGPU/oneAPI.jl/pull/702),
  [#727](https://github.com/JuliaGPU/oneAPI.jl/pull/727)).
- `div(x::Float32, y::Float32)` could be off by one, e.g. `div(1f0, 0.1f0)` returned 10
  instead of 9 ([#640](https://github.com/JuliaGPU/oneAPI.jl/pull/640)).
- Kernels comparing `Rational`s, or using `reinterpret`, failed to compile
  ([#707](https://github.com/JuliaGPU/oneAPI.jl/pull/707),
  [#733](https://github.com/JuliaGPU/oneAPI.jl/pull/733)).
- `@oneapi` with an argument such as the loop variable of `for op in (max, min)` crashed
  Julia 1.12, 1.13.0 and 1.13.1 ([#685](https://github.com/JuliaGPU/oneAPI.jl/pull/685)).
- Launches on an explicit `ZeCommandQueue` leaked host memory
  ([#713](https://github.com/JuliaGPU/oneAPI.jl/pull/713)), `resize!` to zero length
  threw ([#684](https://github.com/JuliaGPU/oneAPI.jl/pull/684)), and destroying a context
  before the memory allocated in it segfaulted
  ([#716](https://github.com/JuliaGPU/oneAPI.jl/pull/716)).
- `adapt` to a partially specified `oneArray` type returned its input unchanged
  ([#721](https://github.com/JuliaGPU/oneAPI.jl/pull/721)).
- Multithreaded garbage collection could crash on some discrete GPUs, and sub-group
  shuffles of mixed-width tuples returned wrong results on Gen12LP GPUs (fixed in the
  bundled driver) ([#706](https://github.com/JuliaGPU/oneAPI.jl/pull/706),
  [#732](https://github.com/JuliaGPU/oneAPI.jl/pull/732)).

## v2.9 (August 2026)

Kernels, copies and fills are submitted through one in-order immediate command list per
task, instead of a new command list for every operation that the GC then had to clean up.

*Technically breaking changes*:

- Drivers that can't create in-order immediate command lists are no longer supported.
  `global_queue` now returns the queue used for oneMKL calls rather than the one kernels
  are submitted to; use `synchronize()` to wait for launched kernels and copies
  ([#610](https://github.com/JuliaGPU/oneAPI.jl/pull/610)).

*Bug fixes*:

- The driver aborted the process when it couldn't allocate scratch memory for a kernel
  that spills many registers. The first launch of such a kernel now waits for in-flight
  work and runs the GC first ([#609](https://github.com/JuliaGPU/oneAPI.jl/pull/609)).

### v2.9.3 (October 2026)

Backports for the 2.9 series, released alongside v2.10.0.

*Bug fixes*:

- `@index(Global, Linear)` in KernelAbstractions kernels was wrong when the work-group
  size didn't divide the `ndrange`, which broke GPUArrays operations built on it: e.g.
  `x[:, 1:2]` of a 513×3 matrix returned zeros, `permutedims` of some arrays gave wrong
  results, and `rmul!` could page-fault
  ([#738](https://github.com/JuliaGPU/oneAPI.jl/pull/738)).

### v2.9.2 (September 2026)

Requires GPUArrays 11.5.14, GPUCompiler 2.8 and version 23 of the SPIR-V back-end and
translator ([#630](https://github.com/JuliaGPU/oneAPI.jl/pull/630),
[#632](https://github.com/JuliaGPU/oneAPI.jl/pull/632),
[#633](https://github.com/JuliaGPU/oneAPI.jl/pull/633)).

*New features*:

- Objects that kernels allocate, such as boxed values, come from a 1 KiB heap private to
  each work-item, so kernels like `sqrt.(::oneArray{ComplexF32})` compile again with
  current versions of GPUCompiler ([#631](https://github.com/JuliaGPU/oneAPI.jl/pull/631)).

*Bug fixes*:

- On Julia 1.13, matrix-vector products of `oneArray`s went to CPU BLAS instead of oneMKL
  ([#630](https://github.com/JuliaGPU/oneAPI.jl/pull/630)).
- `mul!(C, A, B, α, β)` with an empty inner dimension zeroed `C` instead of scaling it by
  `β`, and kernels launched over an empty range, as by `rmul!` of a 0×N matrix, threw a
  `DivideError` ([#628](https://github.com/JuliaGPU/oneAPI.jl/pull/628)).

### v2.9.1 (August 2026)

Restricts GPUCompiler to versions 2.0 through 2.2.1, as kernels such as
`sqrt.(::oneArray{ComplexF32})` failed to compile with 2.2.2
([#622](https://github.com/JuliaGPU/oneAPI.jl/pull/622)).

## v2.8 (August 2026)

oneAPI.jl can run on Intel's long-term-support (LTS) driver stack, as deployed on Aurora
and other data center systems: with the system driver selected, `ONEAPI_LTS=1` enables
the necessary workarounds ([#574](https://github.com/JuliaGPU/oneAPI.jl/pull/574)). On
that stack, kernels are compiled with the Khronos SPIR-V translator and without
`BFloat16` support, and some miscompiled reductions are avoided.
`ONEAPI_SYNC_EACH_SUBMISSION=1` works around lost work when several processes share a GPU
tile.

### v2.8.2 (August 2026)

*New features*:

- FFTs can transform a contiguous subset of the dimensions, as in `fft(A, 2)` or
  `fft(A, (2, 3))` ([#615](https://github.com/JuliaGPU/oneAPI.jl/pull/615)).

*Bug fixes*:

- Multi-dimensional `brfft` only transformed the first column, and `irfft` was inaccurate
  ([#615](https://github.com/JuliaGPU/oneAPI.jl/pull/615)).
- Copying an `Array` to the GPU could corrupt the data if the source was garbage collected
  before the copy ran. Uploads from host arrays now wait for the copy to finish
  ([#618](https://github.com/JuliaGPU/oneAPI.jl/pull/618)).

### v2.8.1 (August 2026)

*New features*:

- KernelAbstractions launches have less host overhead and `fill!` no longer waits for the
  GPU ([#605](https://github.com/JuliaGPU/oneAPI.jl/pull/605)). oneMKL functions
  returning a scalar, such as `dot` and `norm`, are faster
  ([#604](https://github.com/JuliaGPU/oneAPI.jl/pull/604)).

*Bug fixes*:

- Using oneAPI.jl from several tasks at once could create duplicate contexts or mix up the
  arguments of concurrent launches of the same kernel. Each task now also has its own
  default random number generator ([#611](https://github.com/JuliaGPU/oneAPI.jl/pull/611)).
- Kernels that spill many registers were launched with work-group sizes that needed very
  large scratch allocations ([#605](https://github.com/JuliaGPU/oneAPI.jl/pull/605)).
- Multiplying arrays of element types that can't be converted from `Bool`, such as
  `SVector`s, threw a `MethodError`
  ([#608](https://github.com/JuliaGPU/oneAPI.jl/pull/608)).

## v2.7 (July 2026)

Kernels are compiled with LLVM's SPIR-V back-end instead of the Khronos translator
([#491](https://github.com/JuliaGPU/oneAPI.jl/pull/491)), and `Core.BFloat16` arrays are
supported on Julia 1.12 and later, on GPUs that support the type
([#568](https://github.com/JuliaGPU/oneAPI.jl/pull/568)).
Bundles NEO 26.18 ([#581](https://github.com/JuliaGPU/oneAPI.jl/pull/581)), and requires
SPIRVIntrinsics 1.

*Bug fixes*:

- `using oneAPI` failed on Windows ([#580](https://github.com/JuliaGPU/oneAPI.jl/pull/580)).
- `@synchronize` in KernelAbstractions kernels, and the work-group reductions behind `sum`
  and `mapreduce`, didn't order memory accesses, so updates to local memory could be lost
  ([#587](https://github.com/JuliaGPU/oneAPI.jl/pull/587)).
- FFT plans could corrupt later FFTs and crash at exit
  ([#586](https://github.com/JuliaGPU/oneAPI.jl/pull/586)), and kernels reading arrays in
  host memory could page-fault ([#585](https://github.com/JuliaGPU/oneAPI.jl/pull/585)).

### v2.7.3 (August 2026)

*Bug fixes*:

- `oneAPI.atomic_add!` and `atomic_sub!` on `Float32` failed to compile on discrete GPUs
  since v2.7.0 ([#595](https://github.com/JuliaGPU/oneAPI.jl/pull/595)).
- Multiplying a `oneSparseMatrixCSC` with a vector or matrix computed the product with
  its transpose, or threw a `CanonicalIndexError` for complex elements
  ([#602](https://github.com/JuliaGPU/oneAPI.jl/pull/602)).

### v2.7.2 (August 2026)

Builds against oneMKL 2025.3.1 (oneAPI_Support_jll 0.10)
([#599](https://github.com/JuliaGPU/oneAPI.jl/pull/599)).

*Bug fixes*:

- In-place reductions into an output with fewer dimensions than the input returned a
  reshaped wrapper instead of the output array
  ([#597](https://github.com/JuliaGPU/oneAPI.jl/pull/597)).

### v2.7.1 (July 2026)

Requires GPUCompiler 2, with which compiled kernels are cached in package images on Julia
1.11 and later ([#593](https://github.com/JuliaGPU/oneAPI.jl/pull/593)).

*Bug fixes*:

- Creating a view could fail with "Attempt to copy a freed reference" when the parent array
  was garbage collected at the same time
  ([#594](https://github.com/JuliaGPU/oneAPI.jl/pull/594)).

## v2.6 (December 2025)

`sort!`, `sortperm` and `sortperm!` work on `oneArray`s, and floating-point atomics are
supported. AcceleratedKernels is a regular dependency again, so `cumsum` and `findall`
work without loading it. Requires KernelAbstractions 0.9.39, and bundles NEO 25.44
([#534](https://github.com/JuliaGPU/oneAPI.jl/pull/534),
[#554](https://github.com/JuliaGPU/oneAPI.jl/pull/554),
[#556](https://github.com/JuliaGPU/oneAPI.jl/pull/556)).

*New features*:

- `oneAPI.atomic_add!`, `atomic_sub!`, `atomic_min!` and `atomic_max!` support `Float32`
  ([#544](https://github.com/JuliaGPU/oneAPI.jl/pull/544)).
- The KernelAbstractions back-end supports unified memory, selecting devices and queue
  priorities ([#556](https://github.com/JuliaGPU/oneAPI.jl/pull/556)).
- Arrays in host or shared memory can be indexed from the CPU without `@allowscalar`
  ([#556](https://github.com/JuliaGPU/oneAPI.jl/pull/556)).
- Sparse matrices can be constructed from GPU vectors, and can be empty
  ([#534](https://github.com/JuliaGPU/oneAPI.jl/pull/534)).

*Bug fixes*:

- `findall` and logical indexing failed for arrays larger than the maximum work-group size,
  and oneMKL calls ran on the task's device instead of the arrays' device
  ([#534](https://github.com/JuliaGPU/oneAPI.jl/pull/534)).
- `fill!` failed on some discrete GPUs
  ([#555](https://github.com/JuliaGPU/oneAPI.jl/pull/555)).

### v2.6.2 (June 2026)

*Bug fixes*:

- `reinterpret` of a view whose offset is not a multiple of the new element size used the
  wrong offset ([#570](https://github.com/JuliaGPU/oneAPI.jl/pull/570)).
- Products with a complex `Symmetric` or a real `Hermitian` matrix called oneMKL routines
  that don't exist for that element type
  ([#577](https://github.com/JuliaGPU/oneAPI.jl/pull/577)).
- Precompiling an environment containing oneAPI.jl could deadlock on Julia 1.10.

### v2.6.1 (February 2026)

*New features*:

- The GC runs when allocated GPU memory exceeds 40% and 80% of the device's memory, so
  unreachable arrays are freed before allocations fail
  ([#565](https://github.com/JuliaGPU/oneAPI.jl/pull/565)), and `oneAPI.versioninfo()`
  lists the versions of the main Julia dependencies
  ([#561](https://github.com/JuliaGPU/oneAPI.jl/pull/561)).

*Bug fixes*:

- Reductions over `Bool` and 8- or 16-bit integer arrays, and `accumulate`, could return
  wrong results, and multiplying a `Symmetric` or `Hermitian` matrix with a vector threw
  ([#563](https://github.com/JuliaGPU/oneAPI.jl/pull/563)).
- Matrix multiplication failed on Julia 1.12.4
  ([#562](https://github.com/JuliaGPU/oneAPI.jl/pull/562)).
- Garbage-collecting sparse matrices could lose the device
  ([#565](https://github.com/JuliaGPU/oneAPI.jl/pull/565)).

## v2.5 (October 2025)

Moves to SPIRVIntrinsics 0.5, which renames the address spaces, makes the argument of
`barrier` mandatory and adds 64-bit integer atomics
([#542](https://github.com/JuliaGPU/oneAPI.jl/pull/542)). Bundles NEO 25.35, and
requires GPUCompiler 1.6.

*Technically breaking changes*:

- The address-space constants in `oneAPI.AS` follow the SPIR-V storage classes: `Global`
  is now `CrossWorkgroup`, `Local` is `Workgroup`, `Constant` is `UniformConstant` and
  `Private` is `Function`. Code that names them, e.g. `oneDeviceArray{T,N,AS.Global}`,
  must be updated ([#542](https://github.com/JuliaGPU/oneAPI.jl/pull/542)).
- `barrier()` requires its memory-fence argument; `barrier(0)` behaves like the old
  `barrier()` ([#542](https://github.com/JuliaGPU/oneAPI.jl/pull/542)).

*New features*:

- Atomic operations in kernels support 64-bit integers
  ([#542](https://github.com/JuliaGPU/oneAPI.jl/pull/542)).

*Bug fixes*:

- On Julia 1.12, `div` of two `Float32` numbers in a kernel computed in `Float64`, which
  not every Intel GPU supports ([#542](https://github.com/JuliaGPU/oneAPI.jl/pull/542)).

### v2.5.1 (November 2025)

*Technically breaking changes*:

- AcceleratedKernels became a weak dependency, so `accumulate`, `cumsum`, `cumprod`,
  `findall` and logical indexing only work after `using AcceleratedKernels`. v2.6 reverts
  this.

*Bug fixes*:

- Kernels updating a field nested inside a struct or tuple could corrupt the adjacent
  fields ([#548](https://github.com/JuliaGPU/oneAPI.jl/pull/548)).
- On systems without an Intel GPU, loading oneAPI.jl logged an error. It now quietly
  reports `oneAPI.functional() == false`, as the other GPU back-ends do
  ([#549](https://github.com/JuliaGPU/oneAPI.jl/pull/549)).

## v2.4 (October 2025)

Supports Julia 1.12. `findall`, logical indexing, `accumulate` and `cumsum` work on
`oneArray`s, implemented with AcceleratedKernels.jl, which becomes a dependency.

*New features*:

- On Julia 1.12, products such as `A' * A`, which LinearAlgebra lowers to `syrk!` and
  `herk!`, use oneMKL
  ([#529](https://github.com/JuliaGPU/oneAPI.jl/pull/529)).
- `findall` on a `oneArray{Bool}`, indexing with a boolean mask, and `accumulate`,
  `cumsum` and `cumprod` are supported
  ([#533](https://github.com/JuliaGPU/oneAPI.jl/pull/533)).
- The low-level oneMKL sparse wrappers accept complex `oneSparseMatrixCSC`s
  ([#528](https://github.com/JuliaGPU/oneAPI.jl/pull/528)).
- Each task's command queue executes operations in submission order
  ([#535](https://github.com/JuliaGPU/oneAPI.jl/pull/535)).

## v2.3 (September 2025)

oneMKL's FFTs are available through AbstractFFTs.jl, and sparse matrices can be stored in
CSC format. Requires oneAPI_Support_jll 0.9.2.

*New features*:

- `fft`, `ifft`, `bfft`, `rfft`, `irfft` and `brfft`, and their plans, work on
  `oneArray`s of `Float32`, `Float64`, `ComplexF32` and `ComplexF64`
  ([#515](https://github.com/JuliaGPU/oneAPI.jl/pull/515)).
- `oneSparseMatrixCSC` stores a sparse matrix in CSC format, and converts from and to
  `SparseMatrixCSC` ([#526](https://github.com/JuliaGPU/oneAPI.jl/pull/526)).
- `oneMKL.version()` returns the version of oneMKL, which `oneAPI.versioninfo()` shows.

## v2.2 (September 2025)

Bundles NEO 25.31 ([#520](https://github.com/JuliaGPU/oneAPI.jl/pull/520)).

## v2.1 (August 2025)

Bundles NEO 25.27 and oneMKL 2025.2 (oneAPI_Support_jll 0.9)
([#513](https://github.com/JuliaGPU/oneAPI.jl/pull/513),
[#516](https://github.com/JuliaGPU/oneAPI.jl/pull/516)).

*Technically breaking changes*:

- `OutOfGPUMemoryError` is no longer exported; refer to it as
  `oneAPI.OutOfGPUMemoryError` ([#513](https://github.com/JuliaGPU/oneAPI.jl/pull/513)).

*New features*:

- `oneMKL.sparse_optimize_gemm!` prepares a `oneSparseMatrixCSR` for repeated products
  ([#513](https://github.com/JuliaGPU/oneAPI.jl/pull/513)).

*Bug fixes*:

- Running out of GPU memory threw an `UndefVarError` instead of an `OutOfGPUMemoryError`
  ([#513](https://github.com/JuliaGPU/oneAPI.jl/pull/513)).

### v2.1.1 (August 2025)

*Bug fixes*:

- oneMKL calls returned before the library had finished, so results such as `norm` could
  be wrong. Every oneMKL call now waits for its completion
  ([#518](https://github.com/JuliaGPU/oneAPI.jl/pull/518)).

## v2.0 (January 2025)

GPUArrays 11 implements its generic array operations with KernelAbstractions.jl, and
oneAPI.jl now builds on it ([#475](https://github.com/JuliaGPU/oneAPI.jl/pull/475),
[#478](https://github.com/JuliaGPU/oneAPI.jl/pull/478)). The device intrinsics moved to
SPIRVIntrinsics.jl, and are now consistently 1-based
([#477](https://github.com/JuliaGPU/oneAPI.jl/pull/477)). Bundles oneMKL 2025.0
(oneAPI_Support_jll 0.7) ([#480](https://github.com/JuliaGPU/oneAPI.jl/pull/480)), and
requires GPUArrays 11.1.

*Breaking changes*:

- The optional dimension argument of the work-item intrinsics (`get_global_id`,
  `get_local_id`, `get_group_id`, `get_global_size`, etc.) is 1-based, like the indices
  they return: `get_local_id(0)` must become `get_local_id(1)`, or simply
  `get_local_id()` ([#477](https://github.com/JuliaGPU/oneAPI.jl/pull/477)).
- The deprecated `@LocalMemory` macro is removed; use `oneLocalArray(T, dims)`
  ([#477](https://github.com/JuliaGPU/oneAPI.jl/pull/477)).
- GPUArrays 11 removed its `gpu_call` kernel interface, and with it oneAPI.jl's
  `oneArrayBackend`. Kernels written against `gpu_call` must be ported to
  KernelAbstractions.jl, using `oneAPIBackend()`
  ([#475](https://github.com/JuliaGPU/oneAPI.jl/pull/475)).

*Bug fixes*:

- `oneMKL.gesvd!` returned an uninitialized matrix for singular vectors that oneMKL
  writes into `A` ([#485](https://github.com/JuliaGPU/oneAPI.jl/pull/485)).

### v2.0.3 (May 2025)

Bundles oneMKL 2025.1 (oneAPI_Support_jll 0.8)
([#498](https://github.com/JuliaGPU/oneAPI.jl/pull/498)), and uses version 20 of the
SPIR-V translator ([#501](https://github.com/JuliaGPU/oneAPI.jl/pull/501)).

*Bug fixes*:

- Kernels using atomic operations on both local and global memory failed to compile
  ([#501](https://github.com/JuliaGPU/oneAPI.jl/pull/501)).

### v2.0.2 (February 2025)

*Bug fixes*:

- oneAPI.jl failed to load on platforms without the oneAPI driver, such as macOS. It now
  loads there, without being functional, so other packages can depend on it.

### v2.0.1 (January 2025)

*New features*:

- `oneArray` allocations can be reused with `GPUArrays.@cached`
  ([#487](https://github.com/JuliaGPU/oneAPI.jl/pull/487)), and the compiler can remove
  bounds checks that are redundant with a manual check in the kernel
  ([#486](https://github.com/JuliaGPU/oneAPI.jl/pull/486)).

## v1.6 (August 2024)

Bundles NEO 24.22.

*Technically breaking changes*:

- Julia 1.10 is required; 1.8 and 1.9 are no longer supported
  ([#452](https://github.com/JuliaGPU/oneAPI.jl/pull/452)).

*New features*:

- `OutOfGPUMemoryError` is exported
  ([#451](https://github.com/JuliaGPU/oneAPI.jl/pull/451)).

*Bug fixes*:

- Indexing a reshaped array in a kernel failed to compile
  ([#449](https://github.com/JuliaGPU/oneAPI.jl/pull/449)).
- Loading oneAPI.jl on native Windows failed.

### v1.6.1 (October 2024)

Bundles oneMKL 2024.2 (oneAPI_Support_jll 0.6) and NEO 24.26
([#456](https://github.com/JuliaGPU/oneAPI.jl/pull/456),
[#464](https://github.com/JuliaGPU/oneAPI.jl/pull/464)).

*Bug fixes*:

- `exp` of complex numbers, and `sincos`, failed to compile in kernels
  ([#443](https://github.com/JuliaGPU/oneAPI.jl/pull/443)).
- `resize!` could lose the contents of the array
  ([#459](https://github.com/JuliaGPU/oneAPI.jl/pull/459)).
- Copies between an `Array` and a shared or host-memory `oneArray` didn't wait for
  preceding GPU work ([#460](https://github.com/JuliaGPU/oneAPI.jl/pull/460)).

## v1.5 (May 2024)

Supports Intel Data Center GPU Max (Ponte Vecchio), wraps much more of oneMKL (LAPACK,
batched LAPACK and sparse BLAS), and has minimal support for native Windows. Supports
Julia 1.11. Requires GPUArrays 10 and Adapt 4, and bundles oneMKL 2024.1
(oneAPI_Support_jll 0.5) and NEO 24.13.

*New features*:

- Ponte Vecchio GPUs are supported
  ([#417](https://github.com/JuliaGPU/oneAPI.jl/pull/417),
  [#438](https://github.com/JuliaGPU/oneAPI.jl/pull/438)).
- oneMKL's LAPACK is wrapped (`potrf!`, `getrf!`, `geqrf!`, `gesvd!`, `syevd!` and more),
  and extends the corresponding `LinearAlgebra.LAPACK` functions for `oneMatrix`
  arguments. Batched versions of the Cholesky, LU and QR routines take a `Vector` of
  `oneMatrix` ([#376](https://github.com/JuliaGPU/oneAPI.jl/pull/376),
  [#409](https://github.com/JuliaGPU/oneAPI.jl/pull/409),
  [#411](https://github.com/JuliaGPU/oneAPI.jl/pull/411)).
- Sparse matrices: `oneMKL.oneSparseMatrixCSR` and `oneSparseMatrixCOO` convert from and
  to `SparseMatrixCSC`, and multiplying a CSR matrix with a `oneVector` or `oneMatrix`, or
  solving a triangular system with it, uses oneMKL's sparse BLAS
  ([#400](https://github.com/JuliaGPU/oneAPI.jl/pull/400),
  [#410](https://github.com/JuliaGPU/oneAPI.jl/pull/410),
  [#412](https://github.com/JuliaGPU/oneAPI.jl/pull/412),
  [#413](https://github.com/JuliaGPU/oneAPI.jl/pull/413)).
- More BLAS wrappers (`dgmm`, `spmv`, `spr!` and `tbsv`), and `Float16` matrix
  multiplication uses oneMKL ([#407](https://github.com/JuliaGPU/oneAPI.jl/pull/407),
  [#416](https://github.com/JuliaGPU/oneAPI.jl/pull/416)).
- Array operations, and KernelAbstractions kernels without an explicit work-group size,
  launch with the largest work-group size the kernel supports (or half the device's
  maximum if the driver can't tell), instead of the size Level Zero suggests, which could
  be a single work-item for prime-sized inputs. This also fixes reductions that failed
  with an `InvalidIRError` for some sizes
  ([#431](https://github.com/JuliaGPU/oneAPI.jl/pull/431)).
- Broadcasting preserves the memory type of its inputs (device, shared or host), and
  `is_device`, `is_shared` and `is_host` report an array's memory type
  ([#383](https://github.com/JuliaGPU/oneAPI.jl/pull/383)).
- `resize!` of a `oneVector` ([#436](https://github.com/JuliaGPU/oneAPI.jl/pull/436)), and
  arrays larger than the device's maximum allocation size
  ([#395](https://github.com/JuliaGPU/oneAPI.jl/pull/395)).
- `@oneapi` accepts a bare variable name as a keyword argument, as in
  `@oneapi items groups kernel(...)`
  ([#380](https://github.com/JuliaGPU/oneAPI.jl/pull/380)).
- Minimal support for native Windows, without oneMKL. WSL remains the recommended option
  ([#394](https://github.com/JuliaGPU/oneAPI.jl/pull/394)).

## v1.4 (October 2023)

Moves to GPUArrays 9, so `reshape`, `reinterpret` and contiguous views return
`oneArray`s. Requires GPUCompiler 0.23, and supports Julia 1.10.

*Technically breaking changes*:

- Julia 1.8 is required; 1.6 and 1.7 are no longer supported
  ([#354](https://github.com/JuliaGPU/oneAPI.jl/pull/354)).
- `reshape`, `reinterpret` and contiguous views of a `oneArray` return a `oneArray` that
  shares memory with its parent, instead of a wrapper type
  ([#358](https://github.com/JuliaGPU/oneAPI.jl/pull/358)).
- Creating a `oneArray` with `Float16` or `Float64` elements on a device that doesn't
  support that type throws an error
  ([#358](https://github.com/JuliaGPU/oneAPI.jl/pull/358)).

*New features*:

- On Julia 1.10, multiplication and division with triangular `oneMatrix` wrappers use
  oneMKL ([#330](https://github.com/JuliaGPU/oneAPI.jl/pull/330)).

*Bug fixes*:

- `lmul!` and `rmul!` with a triangular `oneMatrix` threw a `MethodError`, and
  `oneMKL.trmm` overwrote its input
  ([#330](https://github.com/JuliaGPU/oneAPI.jl/pull/330)).

## v1.3 (July 2023)

Moves to LLVM.jl 6, and bundles NEO 23.17. No other user-visible changes.

## v1.2 (April 2023)

oneAPI.jl is now a KernelAbstractions.jl back-end: `oneAPIBackend()` runs
KernelAbstractions 0.9 kernels on Intel GPUs
([#300](https://github.com/JuliaGPU/oneAPI.jl/pull/300)).

### v1.2.3 (June 2023)

*New features*:

- Matrix-vector products use oneMKL's `gemv` instead of a generic kernel
  ([#318](https://github.com/JuliaGPU/oneAPI.jl/pull/318)).

*Bug fixes*:

- `oneAPI.rand` and `oneAPI.randn` returned CPU arrays
  ([#325](https://github.com/JuliaGPU/oneAPI.jl/pull/325)).
- Kernels failed to compile with version 0.3 of the SPIR-V translator, which v1.2.2
  excluded; it is supported again
  ([#320](https://github.com/JuliaGPU/oneAPI.jl/issues/320),
  [#323](https://github.com/JuliaGPU/oneAPI.jl/pull/323)).

### v1.2.2 (May 2023)

*New features*:

- `oneAPI.set_debug!(true)` switches the driver and graphics compiler to debug builds
  with assertions ([#312](https://github.com/JuliaGPU/oneAPI.jl/pull/312)).

*Bug fixes*:

- Kernel compilation failed with version 0.3 of the SPIR-V translator, which is now
  excluded ([#320](https://github.com/JuliaGPU/oneAPI.jl/issues/320)).

### v1.2.1 (April 2023)

Bundles NEO 22.53.25593.

*Bug fixes*:

- Kernels using `Float64` or `Float16` on a device without support for that type weren't
  rejected by the compiler; they now fail with an IR validation error
  ([#310](https://github.com/JuliaGPU/oneAPI.jl/pull/310)).

## v1.1 (March 2023)

Adds batched matrix multiplication and triangular solves from oneMKL, and arrays in shared
memory. Requires GPUCompiler 0.19 and LLVM.jl 5.

*New features*:

- `oneMKL.gemm_batched!`, `gemm_strided_batched!` and `trsm_batched!` (and their
  out-of-place versions) operate on batches of matrices
  ([#287](https://github.com/JuliaGPU/oneAPI.jl/pull/287),
  [#297](https://github.com/JuliaGPU/oneAPI.jl/pull/297)).
- Arrays can be allocated in shared memory, accessible from the host, as in
  `oneVector{Int,oneL0.SharedBuffer}(undef, n)`, and `unsafe_wrap(Array, a)` returns an
  `Array` aliasing such an array's memory
  ([#291](https://github.com/JuliaGPU/oneAPI.jl/pull/291)).
- `oneAPI.return_type(f, tt)` infers the return type of `f` as it would be compiled for
  the GPU.

## v1.0 (February 2023)

oneAPI.jl 1.0 wraps most of oneMKL's BLAS and uses it for the `LinearAlgebra` standard
library, supports Julia 1.9, and supports Intel Arc GPUs (on Linux 6.2 or later). There
are no intentional breaking changes from v0.3; v0.4.0, tagged the same day, has the same
contents. Bundles NEO 22.53.

*New features*:

- The `oneMKL` module wraps most of BLAS levels 1, 2 and 3 for `Float32`, `Float64`,
  `ComplexF32` and `ComplexF64`, and `mul!`, `norm`, `dot`, `axpy!`, `rmul!`, and
  `lmul!` and `ldiv!` with triangular matrices use it
  ([#231](https://github.com/JuliaGPU/oneAPI.jl/pull/231),
  [#235](https://github.com/JuliaGPU/oneAPI.jl/pull/235),
  [#238](https://github.com/JuliaGPU/oneAPI.jl/pull/238),
  [#240](https://github.com/JuliaGPU/oneAPI.jl/pull/240),
  [#241](https://github.com/JuliaGPU/oneAPI.jl/pull/241),
  [#242](https://github.com/JuliaGPU/oneAPI.jl/pull/242),
  [#250](https://github.com/JuliaGPU/oneAPI.jl/pull/250),
  [#253](https://github.com/JuliaGPU/oneAPI.jl/pull/253),
  [#255](https://github.com/JuliaGPU/oneAPI.jl/pull/255),
  [#258](https://github.com/JuliaGPU/oneAPI.jl/pull/258)).
- Running out of memory runs the garbage collector and retries, and throws an
  `OutOfMemoryError` if that doesn't help
  ([#244](https://github.com/JuliaGPU/oneAPI.jl/pull/244)).
- `devices()` lists the devices of the current driver and `device!(i)` selects one by
  index ([#265](https://github.com/JuliaGPU/oneAPI.jl/pull/265)).

*Bug fixes*:

- oneMKL calls could abort the process while creating their SYCL queue
  ([#264](https://github.com/JuliaGPU/oneAPI.jl/pull/264)).
- Broadcasting a type constructor, as in `Float32.(x)`, could fail to compile.
- On platforms without the oneAPI binaries, loading oneAPI.jl threw; it now logs an error
  and `oneAPI.functional()` returns `false`
  ([#274](https://github.com/JuliaGPU/oneAPI.jl/pull/274)).

### v1.0.2 (March 2023)

*New features*:

- `axpby!`, `rotate!` and `reflect!` use oneMKL, and `rmul!`, `norm`, `dot` and `axpy!`
  also use it for `Float16` and `ComplexF16` arrays
  ([#270](https://github.com/JuliaGPU/oneAPI.jl/pull/270),
  [#279](https://github.com/JuliaGPU/oneAPI.jl/pull/279)).

*Bug fixes*:

- Loading oneAPI.jl on platforms without the oneAPI support library, such as Windows,
  failed with an `UndefVarError` ([#289](https://github.com/JuliaGPU/oneAPI.jl/issues/289)).

### v1.0.1 (February 2023)

*Bug fixes*:

- Broadcasting a scalar into an array, as in `x .= 0f0`, failed to compile in v1.0.0
  ([#281](https://github.com/JuliaGPU/oneAPI.jl/pull/281)).

For releases before v1.0, see the
[GitHub releases](https://github.com/JuliaGPU/oneAPI.jl/releases).
