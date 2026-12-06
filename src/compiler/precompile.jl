using PrecompileTools: @setup_workload, @compile_workload

# Exercise the runtime when a GPU can be used while precompiling: allocating, copying,
# launching and displaying all take seconds to compile on first use otherwise. The kernels
# it launches are stored in the package image (see `relocation_lowering`), and compiling
# them also precompiles the compiler.
function precompile_runtime_kernel(a)
    @inbounds a[1] = 1
    return
end
function precompile_runtime()
    a = oneArray(Float32[1, 2, 3])
    Array(a)
    show(IOContext(IOBuffer(), :limit => true), MIME"text/plain"(), a)

    # these compile kernels. on Julia < 1.12, driving GPU compilation during precompilation
    # can leak foreign MethodInstances into host native compilation
    @static if VERSION >= v"1.12-"
        @oneapi precompile_runtime_kernel(a)
        Array(a .+ 1f0)
        Array(oneArray([1]) .+ 1)
        Array(rand(Float32, 2))
    end
    synchronize()
    return
end
# streams are task-local, so run the workload in a task of its own, whose storage can be
# collected along with the streams before the state they are registered in is reset. (from
# a function, as top-level code keeps the values it computes, like the task, alive)
function run_precompile_runtime()
    wait(@async precompile_runtime())
    return
end

@setup_workload begin
    if can_precompile()
        @compile_workload run_precompile_runtime()

        # the state the workload created refers to driver objects of this process. first
        # collect the streams, whose finalizers need that state: free the workload's arrays,
        # then drop the pools, whose freed chunks keep the streams that used them alive.
        Base.@lock stream_registry_lock empty!(stream_registry)
        Base.@lock pending_release_lock empty!(pending_release)
        Base.@lock pending_streams_lock empty!(pending_streams)
        GC.gc(true)
        trim_pools!()
        with_pool_lock(() -> empty!(pools))
        GC.gc(true)

        Base.@lock global_contexts_lock empty!(global_contexts)
        Base.@lock batching_support_lock empty!(batching_support)
        empty!(stagings)
        empty!(staged_devices)
        empty!(eltype_support_cache)
        with_pool_lock(() -> empty!(free_report_slots))
        empty!(_compiler_configs)
        empty!(oneL0.extension_properties_cache)
        Base.@atomic oneL0.deferred_frees.context = WeakRef()
        Base.@atomic oneAPIKernels.device_limits_cache.limits = oneAPIKernels.DeviceLimitsDict()
        empty!(oneAPIKernels.pending_events)
        _allocated_bytes[] = 0
        _total_mem_cache[] = 0
        _memory_limit_cache[] = -1
    end
end

# whatever the probe found, keep it and the driver state out of the package image, and
# count only the compilations of the session that loads it
precompile_probe[] = nothing
oneL0.functional[] = false
compilations[] = 0
