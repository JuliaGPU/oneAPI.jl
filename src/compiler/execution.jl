export @oneapi, zefunction, kernel_convert


## high-level @oneapi interface

const MACRO_KWARGS = [:launch]
const COMPILER_KWARGS = [:kernel, :name, :always_inline, :atomics, :sub_group_size, :register_file, :debug_level]
const LAUNCH_KWARGS = [:groups, :items, :queue]

"""
    @oneapi [kwargs...] kernel(args...)

High-level interface for launching Julia kernels on Intel GPUs using oneAPI.

This macro compiles a Julia function to SPIR-V, prepares the arguments, and optionally
launches the kernel on the GPU.

# Keyword Arguments

## Macro Keywords (compile-time)
- `launch::Bool=true`: Whether to launch the kernel immediately. If `false`, returns the
  compiled kernel object without executing it.

## Compiler Keywords
- `kernel::Bool=false`: Whether to compile as a kernel (true) or device function (false)
- `name::Union{String,Nothing}=nothing`: Explicit name for the kernel
- `always_inline::Bool=false`: Whether to always inline device functions
- `atomics::SPIRVAtomics`: Override the atomic operations GPUCompiler may select SPIR-V
  instructions for, e.g. `atomics=oneAPI.SPIRVAtomics(fadd_f32_global=true)`. This replaces
  the whole descriptor that is otherwise derived from the device and toolchain. Enabling
  operations the device or toolchain doesn't support can make compilation fail, or terminate
  the process from within the driver's compiler (as IGC does for half-precision atomic
  additions on Xe-LP). Disabled floating-point operations are implemented with integer
  compare-and-swap loops instead, and disabling `int64` makes 64-bit atomic operations an
  error.
- `sub_group_size::Union{Int,Nothing}=nothing`: The sub-group size the kernel has to be
  compiled for, one of the device's `oneL0.compute_properties(dev).subGroupSizes`. By
  default, the compiler chooses one.
- `register_file::Symbol=:default`: `:large` gives each hardware thread 256 registers instead
  of 128, which can avoid register spills, but halves the number of threads that fit on the
  device and can lower the maximum work-group size. `:auto` lets the driver's compiler choose
  per kernel. Arc (Xe-HPG), Data Center GPU Max (Xe-HPC) and newer devices support `:large`;
  older ones ignore it. Devices before the Data Center GPU Max treat `:auto` as `:default`.
- `debug_level::Int`: How much to report about exceptions thrown by the kernel (see
  [`KernelException`](@ref)). Defaults to Julia's debug level (the `-g` option).

## Launch Keywords (runtime)
- `groups`: Number of workgroups (required). Can be an integer or tuple.
- `items`: Number of work-items per workgroup (required). Can be an integer or tuple.
- `queue=global_stream(...)`: Submission target — the task's `oneStream` by default. An
  explicit `ZeCommandQueue` is also accepted and submits each launch as a command list;
  exceptions thrown by such launches are not reported.

# Examples

```julia
# Simple vector addition kernel
function vadd(a, b, c)
    i = get_global_id()
    @inbounds c[i] = a[i] + b[i]
    return
end

a = oneArray(rand(Float32, 1024))
b = oneArray(rand(Float32, 1024))
c = similar(a)

# Launch with 4 workgroups of 256 items each
@oneapi groups=4 items=256 vadd(a, b, c)

# Compile without launching
kernel = @oneapi launch=false vadd(a, b, c)
kernel(a, b, c; groups=4, items=256)  # Launch later
```

See also: `zefunction`, `kernel_convert`
"""
macro oneapi(ex...)
    call = ex[end]
    kwargs = map(ex[1:end-1]) do kwarg
        if kwarg isa Symbol
            :($kwarg = $kwarg)
        elseif Meta.isexpr(kwarg, :(=))
            kwarg
        else
            throw(ArgumentError("Invalid keyword argument '$kwarg'"))
        end
    end

    # destructure the kernel call
    Meta.isexpr(call, :call) || throw(ArgumentError("second argument to @oneapi should be a function call"))
    f = call.args[1]
    args = call.args[2:end]

    code = quote end
    _, var_exprs = assign_args!(code, args)

    # group keyword argument
    macro_kwargs, compiler_kwargs, call_kwargs, other_kwargs =
        split_kwargs(kwargs, MACRO_KWARGS, COMPILER_KWARGS, LAUNCH_KWARGS)
    if !isempty(other_kwargs)
        key,val = first(other_kwargs).args
        throw(ArgumentError("Unsupported keyword argument '$key'"))
    end

    # handle keyword arguments that influence the macro's behavior
    launch = true
    for kwarg in macro_kwargs
        key,val = kwarg.args
        if key == :launch
            isa(val, Bool) || throw(ArgumentError("`launch` keyword argument to @cuda should be a constant value"))
            launch = val::Bool
        else
            throw(ArgumentError("Unsupported keyword argument '$key'"))
        end
    end
    if !launch && !isempty(call_kwargs)
        error("@oneapi with launch=false does not support launch-time keyword arguments; use them when calling the kernel")
    end

    # FIXME: macro hygiene wrt. escaping kwarg values (this broke with 1.5)
    #        we esc() the whole thing now, necessitating gensyms...
    push!(code.args,
        :($compile_and_launch($f, ($(var_exprs...),), $(Val(launch)),
                              (; $(call_kwargs...)), (; $(compiler_kwargs...)))))

    return esc(quote
        let
            $code
        end
    end)
end


# convert the arguments, call the compiler and launch the kernel while keeping the original
# arguments alive. this is a function rather than part of the macro expansion so that the
# arguments have concrete types when they are preserved: `GC.@preserve` of a value that is a
# union of singletons, e.g. `op` in `for op in (max, min)`, crashes codegen on Julia 1.12 and
# 1.13.0-1.13.1 (JuliaLang/julia#63482).
@inline function compile_and_launch(f::F, args::Tuple, ::Val{launch},
                                    call_kwargs::NamedTuple,
                                    compiler_kwargs::NamedTuple) where {F,launch}
    GC.@preserve f args begin
        kernel_f = kernel_convert(f)
        kernel_args = convert_arguments(args)
        kernel_tt = Tuple{ntuple(i -> Core.Typeof(kernel_args[i]), Val(length(args)))...}
        kernel = zefunction(kernel_f, kernel_tt; compiler_kwargs...)
        if launch
            launch_managed(kernel, f, args; call_kwargs...)
            kernel
        else
            with_source(kernel, f)
        end
    end
end


## argument conversion

# conversion doesn't take ownership of the arrays' memory, since the launch target isn't
# known yet. instead, the allocations are collected, if requested, so that the launch can
# take ownership of them right before submitting the kernel.
struct KernelAdaptor
  refs::Union{Nothing, Vector{AnyDataRef}}
end
KernelAdaptor() = KernelAdaptor(nothing)

# device pointers are passed as global pointers; a plain `Ptr` is a private pointer in SPIR-V
Adapt.adapt_storage(to::KernelAdaptor, p::ZePtr{T}) where {T} =
  reinterpret(LLVMPtr{T,AS.CrossWorkgroup}, p)

# convert oneAPI host arrays to device arrays
function Adapt.adapt_storage(to::KernelAdaptor, xs::oneArray{T,N}) where {T,N}
  to.refs === nothing || push!(to.refs, xs.data)
  check_alignment(xs, device_pointer(xs))
  ptr = reinterpret(LLVMPtr{T,AS.CrossWorkgroup}, device_pointer(xs))
  oneDeviceArray{T,N,AS.CrossWorkgroup}(size(xs), ptr, xs.maxsize - xs.offset)
end

# CPU arrays would otherwise only be rejected by the compiler, with an error that dumps the
# full argument type
Adapt.adapt_storage(::KernelAdaptor, xs::Array) =
    throw(ArgumentError("""cannot use a CPU array ($(typeof(xs))) in a oneAPI kernel.
                           Convert it to a GPU array first, e.g. using `oneArray(x)`."""))

# Base.RefValue isn't GPU compatible, so provide a compatible alternative.
# TODO: port improvements from CUDA.jl
struct ZeRefValue{T} <: Ref{T}
  x::T
end
Base.getindex(r::ZeRefValue) = r.x
Adapt.adapt_structure(to::KernelAdaptor, r::Base.RefValue) = ZeRefValue(adapt(to, r[]))

# broadcast sometimes passes a ref(type), resulting in a GPU-incompatible DataType box.
# avoid that by using a special kind of ref that knows about the boxed type.
struct oneRefType{T} <: Ref{DataType} end
Base.getindex(r::oneRefType{T}) where T = T
Adapt.adapt_structure(to::KernelAdaptor, r::Base.RefValue{<:Union{DataType,Type}}) =
    oneRefType{r[]}()

# case where type is the function being broadcasted
# (on Julia 1.14, the function type parameter is `Core.TypeEgal{T} <: Type{T}`)
Adapt.adapt_structure(to::KernelAdaptor,
                      bc::Broadcast.Broadcasted{Style, <:Any, <:Type{T}}) where {Style, T} =
    Broadcast.Broadcasted{Style}((x...) -> T(x...), adapt(to, bc.args), bc.axes)

# functions that capture a type, e.g., `Base.Fix1(convert, T)` as used by LinearAlgebra,
# which isn't a valid kernel argument either
Adapt.adapt_structure(to::KernelAdaptor, f::Base.Fix1{<:Any, <:Type{T}}) where {T} =
    let g = adapt(to, f.f); (x...) -> g(T, x...) end
Adapt.adapt_structure(to::KernelAdaptor, f::Base.Fix2{<:Any, <:Type{T}}) where {T} =
    let g = adapt(to, f.f); (x...) -> g(x..., T) end

"""
    kernel_convert(x)

This function is called for every argument to be passed to a kernel, allowing it to be
converted to a GPU-friendly format. By default, the function does nothing and returns the
input object `x` as-is.

Do not add methods to this function, but instead extend the underlying Adapt.jl package and
register methods for the the `oneAPI.KernelAdaptor` type.
"""
kernel_convert(arg, refs=nothing) = adapt(KernelAdaptor(refs), arg)

# unrolled, as `map` over a tuple of 32 or more elements isn't inferred, making the launch
# dispatch and allocate for every argument
@inline convert_arguments(args::Tuple, refs=nothing) =
    ntuple(@inline(i -> kernel_convert(args[i], refs)), Val(length(args)))


## abstract kernel functionality

abstract type AbstractKernel{F,TT} end

# Build the types and expressions `call` passes to `onecall`. Use vectors in a separate
# helper so argument handling compiles once for all argument counts.
function call_arguments(@nospecialize(F), @nospecialize(TT), nargs::Int)
    params = Any[F, TT.parameters...]    # Base.signature_type with a function type
    exprs = Any[:(kernel.f); Any[:(args[$i]) for i in 1:nargs]]

    # Add GPUCompiler's hidden state argument here so `onecall` can also call foreign kernels.
    call_t = Type[KernelState]
    call_args = Any[:(KernelState(queue, kernel.fun))]

    for (dt, ex) in zip(params, exprs)
        # filter out ghost arguments that shouldn't be passed
        (isghosttype(dt) || Core.Compiler.isconstType(dt)) && continue

        # replace non-isbits arguments (they should be unused, or compilation would have
        # failed)
        if isbitstype(dt)
            push!(call_t, dt)
            push!(call_args, ex)
        else
            push!(call_t, Ptr{Any})
            push!(call_args, :C_NULL)
        end
    end

    return Base.to_tuple_type(call_t), call_args
end

@inline @generated function call(kernel::AbstractKernel{F,TT}, args::Tuple;
                                 queue=global_stream(context(), device()),
                                 call_kwargs...) where {F,TT}
    call_tt, call_args = call_arguments(F, TT, fieldcount(args))
    quote
        onecall(kernel.fun, $call_tt, ($(call_args...),); queue, call_kwargs...)
    end
end


## host-side kernels

struct HostKernel{F,TT} <: AbstractKernel{F,TT}
    f::F
    fun::ZeKernel

    # the callable the kernel was compiled from, whose memory launches take ownership of.
    # only set on the kernels `@oneapi launch=false` returns, as the cached ones are shared
    # by every callable that converts to `f`.
    source::Any

    # which arguments `fun` takes through memory, as they are too large to pass by value:
    # `nothing` or a `GPUCompiler.ParamSpillPlan`. Not a `Union`, as Julia 1.10 then splits
    # the constructor in `with_source` and copies `f` in both branches, which takes LLVM
    # minutes to optimize when `f` captures a large tuple.
    spill::Any
end
HostKernel{F,TT}(f, fun::ZeKernel) where {F,TT} = HostKernel{F,TT}(f, fun, nothing, nothing)

with_source(kernel::HostKernel{F,TT}, source) where {F,TT} =
    HostKernel{F,TT}(kernel.f, kernel.fun, source, kernel.spill)

# Upper bound on the spill (scratch) memory a single work-group may require, in bytes.
#
# The driver allocates `spillMemSize * group_size` of scratch per work-group. `maxGroupSize`
# does not account for spill, so a heavily spilling kernel is reported as launchable at a
# group size whose scratch demand is enormous: on a Data Center GPU Max 1550, a kernel
# spilling 3648 B/thread is reported launchable at 1024 items/group, i.e. ~3.7 MB of scratch
# for one work-group.
#
# Level Zero exposes no scratch-space query, so the budget is a conservative constant rather
# than a derived one.
const MAX_GROUP_SCRATCH = 1024 * 1024

function launch_configuration(kernel::HostKernel{F,TT}) where {F,TT}
    # Level Zero's zeKernelSuggestGroupSize provides a launch configuration
    # that exactly cover the input size. This can result in very awkward
    # configurations, so roll our own version that behaves like CUDA's
    # occupancy API and assumes the kernel still does bounds checking.

    max_group_size = oneL0.max_group_size(kernel.fun)
    group_size = if max_group_size !== missing
        max_group_size
    else
        # without the MAX_GROUP_SIZE extension, we need to be conservative
        dev = kernel.fun.mod.device
        compute_props = oneL0.compute_properties(dev)
        max_size = compute_props.maxTotalGroupSize

        ## when the kernel uses many registers (which we can't query without
        ## extensions that landed _after_ MAX_GROUP_SIZE, so don't bother)
        ## the groupsize should be halved
        group_size = max_size ÷ 2
    end

    # keep a spilling kernel's per-group scratch within budget. CUDA.jl gets this for free
    # from an occupancy API that is register-pressure aware; Level Zero reports the spill
    # size but does not fold it into `maxGroupSize`, so account for it here. Rounded down to
    # a power of two, both because group sizes want to be anyway and to stay clear of the
    # limit rather than right at it.
    spill = oneL0.spill_mem_size(kernel.fun)
    if spill > 0 && group_size * spill > MAX_GROUP_SCRATCH
        group_size = max(1, prevpow(2, max(1, MAX_GROUP_SCRATCH ÷ spill)))
    end

    # TODO: align the group size based on preferredGroupSize

    return group_size
end


## host-side API

const zefunction_lock = ReentrantLock()

function zefunction(f::F, tt::TT=Tuple{}; kwargs...) where {F,TT}
    # the kernel also depends on the task's context and device, see `zefunction_link`
    kw = values(kwargs)
    linked = GPUCompiler.cached_lookup(KernelLinker(F, tt, kw), LinkedKernel,
                                       F, tt, (context(), device(), kw))
    return HostKernel{F,tt}(f, linked.fun, nothing, linked.spill)
end

# a linked kernel, and the arguments it takes through memory (see `link_with_budget`).
# a struct, as the results of `cached_lookup` have to be of a concrete type.
struct LinkedKernel
    fun::ZeKernel
    spill::Union{Nothing, GPUCompiler.ParamSpillPlan}
end

# What `zefunction` calls when the kernel isn't cached: a callable struct rather than a
# closure, whose type would depend on the kernel's, compiling it (and the inlined
# `methodinstance`) again for every kernel.
struct KernelLinker{K}
    ft::Type
    tt::Type
    kw::K
end
function (l::KernelLinker)()
    limit = oneL0.module_properties(device()).maxArgumentsSize
    # (a driver that doesn't report a limit leaves it to the compiler)
    limit > 0 || return link_with_budget(l, nothing)

    # XXX: IGC can also fail to build kernels whose arguments are within the limit ("Kernel
    # inputs exceed total register size"), e.g. one looping over a 1 KB tuple, on DG2 and
    # PVC alike. so if they take more than half the limit by value, retry with half the
    # limit when that happens. if they don't fit in that, build the first kernel again to
    # report its build log.
    types = Any[kernel_argument_type(T) for T in (l.ft, l.tt.parameters...)]
    retry = kernel_arguments_size(types) > limit ÷ 2
    try
        try
            return link_with_budget(l, limit; log=!retry)
        catch err
            retry && err isa oneL0.ZeError &&
                err.code == oneL0.ZE_RESULT_ERROR_MODULE_BUILD_FAILURE || rethrow()
        end
        try
            return link_with_budget(l, limit ÷ 2)
        catch err
            err isa GPUCompiler.ParamBudgetError || rethrow()
        end
        return link_with_budget(l, limit)
    catch err
        err isa GPUCompiler.ParamBudgetError || rethrow()
        name = get(l.kw, :name, nothing)
        name === nothing && (name = kernel_name(l.ft))
        msg = """The arguments of kernel `$name` take $(err.plan.param_size) bytes, which \
                 exceeds the device's limit of $limit bytes"""
        isempty(err.plan.spilled) || (msg *= ", also when passing some of them through memory")
        throw(ArgumentError("$msg.\n$(err.details)"))
    end
end

# Compile and link a kernel whose arguments GPUCompiler makes fit in `budget` bytes, by
# passing the largest ones through memory. Returns the kernel and the `ParamSpillPlan`, if
# it passes any, or throws a `GPUCompiler.ParamBudgetError` if they can't be made to fit.
function link_with_budget(l::KernelLinker, budget::Union{Nothing,Int}; log::Bool=true)
    fun, plan = zefunction_link(methodinstance(l.ft, l.tt), log; l.kw...,
                                kernel_param_budget=budget)
    return LinkedKernel(fun, plan === nothing || isempty(plan.spilled) ? nothing : plan)
end

# the parts of `zefunction` that don't depend on the type of the function, kept separate so
# that they are compiled once rather than for every kernel. `log` is whether to report the
# build log of a module that fails to build. Returns the kernel and the arguments the
# compiler passes through memory (a `GPUCompiler.ParamSpillPlan`), if any.
#
# With `narrow_on_spill`, the `sub_group_size` is a preference rather than a requirement: a
# kernel that spills at it is compiled again for a sub-group size of 16, which needs fewer
# registers per hardware thread. A register-blocked matrix multiplication that spills at
# SIMD32 runs 1.6-5x faster at SIMD16 on Xe-LP and Xe-HPG, while kernels that don't spill are
# faster at the wider size (JuliaGPU/oneAPI.jl#772). The narrower kernel is only used if it
# spills less, and if the driver reports that it isn't limited to smaller work-groups.
function zefunction_link(source::Core.MethodInstance, log::Bool=true;
                         narrow_on_spill::Bool=false, kwargs...)
    Base.@lock zefunction_lock begin
        ctx = context()
        dev = device()
        fun, res = link_job(source, ctx, dev, log; kwargs...)

        sub_group_size = get(kwargs, :sub_group_size, nothing)
        if narrow_on_spill && sub_group_size !== nothing && sub_group_size > 16 &&
           oneL0.spill_mem_size(fun) > 0 && oneL0.max_group_size(fun) !== missing &&
           16 in oneL0.compute_properties(dev).subGroupSizes
            narrow = try
                link_job(source, ctx, dev, false; kwargs..., sub_group_size = 16)
            catch err
                # the wider kernel works, so don't fail because the narrower one doesn't
                err isa oneL0.ZeError &&
                    err.code == oneL0.ZE_RESULT_ERROR_MODULE_BUILD_FAILURE || rethrow()
                nothing
            end
            if narrow !== nothing && oneL0.spill_mem_size(narrow[1]) < oneL0.spill_mem_size(fun) &&
               narrow_kernel_fits(oneL0.max_group_size(fun), oneL0.max_group_size(narrow[1]))
                fun, res = narrow
            end
        end

        return fun, res.param_spill
    end
end

# With a large register file, the driver can limit narrower kernels to smaller work-groups;
# keep the wider one then, so that work-group sizes that worked keep working. Drivers without
# the MAX_GROUP_SIZE extension still enforce such a limit, but don't report it.
narrow_kernel_fits(wide_limit, narrow_limit) =
    wide_limit !== missing && narrow_limit !== missing && narrow_limit >= wide_limit

function link_job(source::Core.MethodInstance, ctx::ZeContext, dev::ZeDevice, log::Bool;
                  kwargs...)
    config = compiler_config(dev; kwargs...)::oneAPICompilerConfig
    job = CompilerJob(source, config)

    res = compile_or_lookup(job)::oneAPIResults

    # Resolve the ZeKernel for the active context and device. Linear scan over the
    # session-local cache; almost always n=1, so this is one `===`/`==` compare.
    fun = nothing
    @inbounds for (cached_ctx, cached_dev, cached_kernel) in res.kernels
        if cached_ctx == ctx && cached_dev == dev
            fun = cached_kernel
            break
        end
    end
    if fun === nothing
        fun = link_kernel(res.image::Vector{UInt8}, res.entry::String,
                          res.relocations, res.exception_sites, ctx, dev; log,
                          build_flags=register_file_flags[config.params.register_file])
        # Don't cache session-local kernel handles while precompiling: the results
        # struct is serialized into the package image along with its CodeInstance,
        # and the handles would come back dangling.
        if ccall(:jl_generating_output, Cint, ()) != 1
            push!(res.kernels, (ctx, dev, fun))
        end
    end

    return fun::ZeKernel, res
end

# kernels this session compiled, rather than found cached (e.g. in a package image)
const compilations = Threads.Atomic{Int}(0)

# Look up cached compile artifacts for `job`, compiling on miss. Storage is managed
# by `GPUCompiler.cached_results` (Julia's integrated code cache on 1.11+, which also
# persists artifacts through precompilation; a session-local store on 1.10).
#
# `image === nothing` identifies a `oneAPIResults` that hasn't been compiled yet. Every
# lookup is reported to the `@device_code_*` hook, so reflection observes cached kernels
# without recompiling them.
# Specialize on the target/parameter types so callers can avoid boxing CompilerJob.
# Keep the body out of callers that specialize per kernel.
@noinline function compile_or_lookup(job::CompilerJob)::oneAPIResults
    GPUCompiler.run_compile_hook(job)
    res = GPUCompiler.cached_results(oneAPIResults, job)
    if res === nothing || res.image === nothing
        Threads.atomic_add!(compilations, 1)
        compiled = compile_to_obj(job)
        res = @something res GPUCompiler.cached_results(oneAPIResults, job)
        res.param_spill = compiled.param_spill
        res.image = compiled.image
        res.entry = compiled.entry
        res.relocations = compiled.relocations
        res.exception_sites = compiled.exception_sites
    end
    return res
end

@inline function onecall(kernel::ZeKernel, tt, args::Tuple; groups::ZeDim=1, items::ZeDim=1,
                         queue::Union{oneStream, ZeCommandQueue}=global_stream(context(), device()),
                         roots=nothing)
    Base.@lock kernel begin
        # unrolled, as iterating a heterogeneous tuple would dispatch at run time
        ntuple(Val(length(args))) do i
            oneL0.arguments(kernel)[i] = args[i]
            return
        end
        launch_kernel(kernel, groups, items, queue, roots)
    end
end

# kept out of `onecall`, which is compiled for every kernel signature, as none of this
# depends on it
@noinline function launch_kernel(kernel::ZeKernel, groups::ZeDim, items::ZeDim,
                                 queue::Union{oneStream, ZeCommandQueue}, roots)
    groupsize!(kernel, items)
    launch!(queue, kernel, groups, roots)
end

# `roots` are the references to the memory the kernel uses, which a batch keeps alive
@inline function launch!(s::oneStream, kernel::ZeKernel, groups::ZeDim, roots=nothing)
    mkl_wait!(s)

    # NEO allocates a stream's scratch buffer at the first submission of a kernel whose
    # spill exceeds what is already allocated, and that allocation aborts the process on
    # failure (no null check). Cross each new spill high-water mark deliberately, at the
    # cleanest reachable moment, instead of at a GC-lottery-determined one, and submit
    # the kernel right away.
    spill = oneL0.spill_mem_size(kernel)
    direct = spill > s.scratch_hwm
    direct && scratch_hedge!(s, spill)

    @lock s.lock begin
        check_error(s)
        direct |= !s.batching || s.idle || oneL0.sync_each_submission()
        batch = direct ? nothing : open_batch!(s)
        register_pending!(s)
        note_launch!(s, kernel)
        if batch === nothing
            flush_batch!(s)
            append_launch!(s.immediate, kernel, groups)
            s.idle = false
        else
            append_launch!(batch.list, kernel, groups)
            root!(batch, roots)
            batch.launches += 1
            batch.launches == BATCH_SIZE && flush_batch!(s)
        end
    end
    # wait cooperatively, as `synchronize` does, or the workaround blocks the thread
    oneL0.sync_each_submission() && oneL0.nonblocking_synchronize(s.immediate)
    return
end

# explicit-queue compatibility: `@oneapi queue=...` submits each launch as a command list
@inline function launch!(queue::ZeCommandQueue, kernel::ZeKernel, groups::ZeDim, roots=nothing)
    spill = oneL0.spill_mem_size(kernel)
    spill > queue.scratch_hwm && scratch_hedge!(queue, spill)
    execute!(queue) do list
        append_launch!(list, kernel, groups)
    end
end

# Slow path of the scratch hedge, firing once per (stream, spill tier): retire in-flight
# work, flush deferred releases, and run finalizers so dead driver objects and arrays are
# destroyed before NEO performs its null-check-free scratch allocation. Opt out with
# ONEAPI_SCRATCH_HEDGE=0; the high-water mark is maintained regardless, so the toggle
# only skips the drain.
@noinline function scratch_hedge!(target::Union{oneStream, ZeCommandQueue}, spill::Int)
    if oneL0.SCRATCH_HEDGE[]
        # (without releasing memory batches kept alive: the caller holds locks)
        if target isa oneStream
            err = synchronize_stream!(target)
            err === nothing || throw(err)
        else
            oneL0.synchronize(target)
        end
        oneL0._run_reclaim_callbacks()
        GC.gc(false)
        oneL0.sweep_deferred_frees()
        Threads.atomic_add!(oneL0.SCRATCH_HEDGE_COUNT, 1)
    end
    target.scratch_hwm = spill
    return
end

# `Vararg{Any,N}`, as Julia doesn't specialize a method on varargs it only passes on, and an
# explicit `Core.kwcall` method, as the one lowered from keyword arguments splats them
@inline (kernel::HostKernel)(args::Vararg{Any,N}) where {N} =
    launch_managed(kernel, kernel.source, args)
@inline Core.kwcall(kwargs::NamedTuple, kernel::HostKernel, args::Vararg{Any,N}) where {N} =
    launch_managed(kernel, kernel.source, args; kwargs...)

# launch a kernel, taking ownership of the memory its arguments use, and of the memory
# captured by `source`, the callable the kernel was compiled from (if known): its converted
# form, which the kernel holds, only contains pointers. ownership is taken with the
# allocations locked until the kernel has been submitted, so that other tasks never observe
# it without the work it describes.
@inline function launch_managed(kernel::HostKernel, source, args::Tuple;
                                queue::Union{oneStream, ZeCommandQueue}=global_stream(context(), device()),
                                kwargs...)
    refs = AnyDataRef[]
    source === nothing || kernel_convert(source, refs)
    converted = convert_arguments(args, refs)
    kernel.spill === nothing ||
        return launch_spilled(kernel, source, args, converted, refs, queue, values(kwargs))
    managed = AnyManaged[ref[] for ref in refs]
    ret = GC.@preserve source args @with_ownership queue managed begin
        call(kernel, converted; queue, roots=refs, kwargs...)
    end
    # memory that batches kept alive and turned out to be unused, also while waiting for
    # another stream above. this is the first point without locks held.
    release_pending!()
    return ret
end


## TODO: device-side kernels
