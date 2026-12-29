using oneAPI.oneL0

# ensure that the driver we loaded is a versioned library, matching the Level Zero loader.
# otherwise we risk loading multiple drivers, e.g., if a system driver is available.
# (on Windows, oneAPI.jl uses the installed driver, and doesn't depend on NEO_jll)
if isdefined(oneL0, :NEO_jll) && oneL0.NEO_jll.is_available()
    @test endswith(oneL0.NEO_jll.libze_intel_gpu, ".1")

    # child processes inherit LD_LIBRARY_PATH, where a system driver's directory would
    # override the RUNPATH of every JLL (#778)
    neo_libdir = dirname(oneL0.NEO_jll.libze_intel_gpu)
    @test !in(neo_libdir, split(get(ENV, "LD_LIBRARY_PATH", ""), ':'))
end


@testset "precompilation probe" begin
    # what the precompilation workload found isn't kept in the package image, so it doesn't
    # decide for other precompilation processes, and only applies while precompiling
    @test oneAPI.precompile_probe[] === nothing
    @test !oneAPI.can_precompile()

    # nor is the context the workload freed memory in, whose handle is null once loaded.
    # checked in a fresh process, as freeing memory here replaces it.
    script = "using oneAPI; exit(oneAPI.oneL0.deferred_frees.context.value === nothing ? 0 : 1)"
    @test success(`$(Base.julia_cmd()) --project=$(Base.active_project()) -e $script`)
end


@testset "driver" begin

drvs = drivers()
@assert !isempty(drvs)
drv = first(drvs)
@test drv == drvs[1]
show(devnull, drv)
show(devnull, MIME("text/plain"), drv)

api_version(drv)

properties(drv)
ipc_properties(drv)
extension_properties(drv)

    # the extension list is memoized: it is answered from the cache, and that answer is the
    # one the driver gives
    @test extension_properties(drv) === extension_properties(drv)
    @test extension_properties(drv) == oneL0._extension_properties(drv)

    # Windows drivers older than the oldest tested one are reported at initialization
    @test oneAPI.windows_driver_outdated(v"1.3.33511")
    @test !oneAPI.windows_driver_outdated(v"1.3.40674")
    # only the build field of the reported driver version is compared
    @test oneAPI.windows_driver_outdated(v"1.4.33511")

end

drv = first(drivers())


@testset "device" begin

devs = devices(drv)
@assert !isempty(devs)
dev = first(devs)
@test dev == devs[1]
show(devnull, dev)
show(devnull, MIME("text/plain"), dev)

@test collect(devices()) == collect(devices(drv))
@test device!(dev) == dev

properties(dev)
compute_properties(dev)
module_properties(dev)
float_atomic_properties(dev)
memory_properties(dev)
memory_access_properties(dev)
cache_properties(dev)
image_properties(dev)
p2p_properties(dev, dev)

end

dev = first(devices(drv))


@testset "context" begin

ctx = ZeContext(drv)
show(devnull, ctx)

#status(ctx)

# Julia may finalize a context before what was created in it
ctx = ZeContext(drv)
buf = device_alloc(ctx, dev, 1024)
finalize(ctx)
free(buf)

ctx = ZeContext(drv)
queue = ZeCommandQueue(ctx, dev)
finalize(ctx)
finalize(queue)

# freeing memory not allocated through `device_alloc` and friends leaves the context alone
ctx = ZeContext(drv)
ptr_ref = Ref{Ptr{Cvoid}}()
oneL0.zeMemAllocHost(ctx, Ref(oneL0.ze_host_mem_alloc_desc_t()), 1024, 1, ptr_ref)
free(lookup_alloc(ctx, ptr_ref[]))
free(host_alloc(ctx, 1024))

end

ctx = ZeContext(drv)


@testset "command" begin

groups = command_queue_groups(dev)
@test !isempty(groups)

groups = compute_groups(dev)
group = first(groups)

queue = ZeCommandQueue(ctx, dev, group.ordinal)

list = ZeCommandList(ctx, dev, group.ordinal)
close(list)
execute!(queue, [list])
synchronize(queue)
reset(list)

list = ZeCommandList(ctx, dev, group.ordinal) do list
    @test list isa ZeCommandList
end

execute!(queue) do list
    @test list isa ZeCommandList
end

# lists are reused once they have executed
synchronize(queue)
handles = Set{oneL0.ze_command_list_handle_t}()
for _ in 1:100
    execute!(queue) do list
        push!(handles, list.handle)
    end
    synchronize(queue)
end
@test length(handles) == 1

# including when appending fails
@test_throws ErrorException execute!(queue) do list
    error("append failed")
end
execute!(queue) do list
    @test list.handle in handles
end
synchronize(queue)

end

group = first(compute_groups(dev))
queue = ZeCommandQueue(ctx, dev, group.ordinal)


@testset "fence" begin

fence = ZeFence(queue)

@test !Base.isdone(fence)

execute!(queue, fence) do list
    # do nothing, but signal the fence on completion
end

wait(fence)
@test Base.isdone(fence)

reset(fence)
@test !Base.isdone(fence)

end


@testset "event" begin

ZeEventPool(ctx, 1)
ZeEventPool(ctx, 1, dev)

pool = ZeEventPool(ctx, 1)

event = pool[1]
@test !Base.isdone(event)

signal(event)
ZeCommandList(ctx, dev, group.ordinal) do list
    append_signal!(list, event)
end
@test Base.isdone(event)

wait(event, 1)
ZeCommandList(ctx, dev, group.ordinal) do list
    append_wait!(list, event)
end

reset(event)
ZeCommandList(ctx, dev, group.ordinal) do list
    append_reset!(list, event)
end

# timed_pool = ZeEventPool(ctx, 1; flags=oneL0.ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP)
# timed_event = timed_pool[1]
# @test kernel_timestamp(timed_event).global.start == nothing
# @test kernel_timestamp(timed_event).context.start == nothing
# signal(timed_event) # FIXME: A kernel timestamp event can only be signaled from zeCommandListAppendLaunchKernel et al. functions
# @test kernel_timestamp(timed_event).global.start != nothing
# @test kernel_timestamp(timed_event).context.start != nothing

# a command list that hasn't executed yet is not reused. this submits work that waits on an
# event signaled afterwards, which the ONEAPI_SYNC_EACH_SUBMISSION workaround would deadlock
event = ZeEventPool(ctx, 1)[1]
oneL0.sync_each_submission(false) do
    gated = Ref{oneL0.ze_command_list_handle_t}()
    execute!(queue) do list
        append_wait!(list, event)
        gated[] = list.handle
    end
    execute!(queue) do list
        @test list.handle != gated[]
    end
    signal(event)
    synchronize(queue)
end

end


@testset "GC-safe blocking calls" begin
# a thread blocked in the driver must not keep other threads from collecting garbage
pool = ZeEventPool(ctx, 1)
event = pool[1]
waiting = Threads.Atomic{Bool}(false)
# block on one of `cooperative_wait`'s worker threads. the timeout makes a collection that
# has to wait for the driver call to return fail the test instead of deadlocking it.
waiter = @async oneL0.cooperative_wait(event; spin=false) do event
    waiting[] = true
    try
        wait(event, 10_000_000_000)
        return true
    catch
        return false
    end
end
while !waiting[]
    yield()
end
sleep(0.5)  # let the worker enter the driver
GC.gc()
signal(event)
@test something(fetch(waiter))
end


@testset "barrier" begin

pool = ZeEventPool(ctx, 1)
event = pool[1]

ZeCommandList(ctx, dev, group.ordinal) do list
    append_barrier!(list)
    append_barrier!(list, event)
    append_barrier!(list, event, event)
end

#device_barrier(dev)    # unsupported

end


@testset "module" begin

data = read(joinpath(@__DIR__, "dummy.spv"))
mod = ZeModule(ctx, dev, data)

@test length(kernels(mod)) == 2
@test haskey(kernels(mod), "foo")
@test !haskey(kernels(mod), "baz")
kernel = kernels(mod)["foo"]

suggest_groupsize(kernel, 1024)
groupsize!(kernel, 1)
groupsize!(kernel, (1,))
groupsize!(kernel, (1, 1))
groupsize!(kernel, (1, 1, 1))

kernel = kernels(mod)["bar"]
arguments(kernel)[1] = Int32(42)

@test indirect_access(kernel) == 0
indirect_access!(kernel, oneL0.ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE)
@test indirect_access(kernel) == oneL0.ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE

if !parameter_validation # oneapi-src/level-zero#55
    attrs = source_attributes(kernel)
    @test attrs isa Vector{<:AbstractString}
end

props = properties(kernel)
@test props.numKernelArgs == 1
@test props.requiredGroupSize isa oneL0.ZeDim3


@testset "kernel execution" begin

ZeCommandList(ctx, dev, group.ordinal) do list
    append_launch!(list, kernel, 1)
end

pool = ZeEventPool(ctx, 2)
signal_event = pool[1]
wait_event = pool[2]

# This is a submit-then-signal pattern: the kernel is gated on `wait_event`, which is
# only signaled *after* submission. The ONEAPI_SYNC_EACH_SUBMISSION=1 workaround (Aurora
# LTS) makes `execute!` block in zeCommandQueueSynchronize right after submitting, which
# would deadlock here since the kernel cannot retire before `wait_event` is signaled. No
# production code path submits event-gated work, so disable the workaround just here.
oneL0.sync_each_submission(false) do
    execute!(queue) do list
        append_launch!(list, kernel, 1, signal_event, wait_event)
    end
    @test !Base.isdone(signal_event)

    signal(wait_event)
    synchronize(queue)
    @test Base.isdone(signal_event)
end

end

end


@testset "memory" begin

buf = device_alloc(ctx, dev, 1024)
props = properties(buf)
@test props.device == dev
@test props.type == oneL0.ZE_MEMORY_TYPE_DEVICE
@test_throws ArgumentError convert(Ptr{Cvoid}, buf)
ptr = convert(ZePtr{Cvoid}, buf)
@test lookup_alloc(ctx, ptr) isa typeof(buf)
free(buf)

buf = host_alloc(ctx, 1024)
props = properties(buf)
@test props.type == oneL0.ZE_MEMORY_TYPE_HOST
ptr = convert(ZePtr{Cvoid}, buf)
@test lookup_alloc(ctx, ptr) isa typeof(buf)
ptr = convert(Ptr{Cvoid}, buf)
@test lookup_alloc(ctx, ptr) isa typeof(buf)
free(buf)

buf = shared_alloc(ctx, dev, 1024)
props = properties(buf)
@test props.type == oneL0.ZE_MEMORY_TYPE_SHARED
ptr = convert(ZePtr{Cvoid}, buf)
@test lookup_alloc(ctx, ptr) isa typeof(buf)
ptr = convert(Ptr{Cvoid}, buf)
@test lookup_alloc(ctx, ptr) isa typeof(buf)
free(buf)

# memory whose freeing was deferred is released once the GPU is done with it, and memory
# is freed again. this submits work that waits on an event signaled afterwards, which the
# ONEAPI_SYNC_EACH_SUBMISSION workaround would deadlock.
if !oneL0.LTS[]
    script = raw"""
        using Test, oneAPI, oneAPI.oneL0
        @testset "deferred frees" begin
            ctx, dev = context(), device()
            queue = ZeCommandQueue(ctx, dev)
            event = ZeEventPool(ctx, 1)[1]
            pattern = host_alloc(ctx, 1)
            if parse(Int, get(ENV, "EnableHostUsmAllocationPool", "0")) > 0
                # memory from a pool has the ID of the pool's allocation
                probe = host_alloc(ctx, 64)
                @test properties(probe).id == properties(pattern).id
                free(probe)
            end
            # NEO keeps memory of up to 256 MiB for reuse, whose address then remains valid
            buf = device_alloc(ctx, dev, 2^28 + 1)
            oneL0.sync_each_submission(false) do
                execute!(queue) do list
                    append_wait!(list, event)
                    append_fill!(list, pointer(buf), convert(Ptr{Cvoid}, pattern), 1, 1024)
                end
            end
            free(buf; policy=oneL0.ZE_DRIVER_MEMORY_FREE_POLICY_EXT_FLAG_DEFER_FREE)
            oneL0.sweep_deferred_frees()    # doesn't wait for the GPU
            @test properties(buf).type == oneL0.ZE_MEMORY_TYPE_DEVICE
            signal(event)
            synchronize(queue)
            @test properties(buf).type == oneL0.ZE_MEMORY_TYPE_DEVICE
            oneL0.sweep_deferred_frees()
            @test properties(buf).type == oneL0.ZE_MEMORY_TYPE_UNKNOWN
            free(pattern)
        end
    """
    include_string(Module(), script)

    # Xe2 and newer GPUs serve small allocations from pools, and freeing memory from a pool
    # doesn't release deferred frees. they also keep freed memory for reuse. enable both,
    # which other GPUs only do with NEO's debug keys. (the child doesn't need coverage,
    # which on Julia 1.10 also disables package images and makes it compile oneAPI.jl)
    cmd = `$(Base.julia_cmd()) --code-coverage=none --pkgimages=yes
           --project=$(Base.active_project()) -e $script`
    cmd = addenv(cmd, "NEOReadDebugKeys" => "1",
                 "EnableHostUsmAllocationPool" => "2", "EnableDeviceUsmAllocationPool" => "2",
                 "ExperimentalEnableHostAllocationCache" => "2",
                 "ExperimentalEnableDeviceAllocationCache" => "8")
    # these keys and pools are specific to the NEO release we ship
    own_driver = oneL0.jll_igc_version() !== nothing
    @test success(pipeline(cmd, stdout=stdout, stderr=stderr)) skip=!own_driver
end

end


@testset "copy" begin

let src = rand(Int, 1024)
    chk = ones(Int, length(src))

    dst = device_alloc(ctx, dev, sizeof(src))

    execute!(queue) do list
        append_copy!(list, pointer(dst), pointer(src), sizeof(src))
        append_barrier!(list)
        append_copy!(list, pointer(chk), pointer(dst), sizeof(src))
    end
    synchronize(queue)
    @test chk == src

    # FIX: Allocate pattern in USM Host Memory
    # Standard Host memory (stack/heap) is not accessible by discrete GPUs for fill patterns.
    # We must use USM Host Memory.
    pattern_val = 42
    pattern_buf = oneL0.host_alloc(ctx, sizeof(Int), Base.datatype_alignment(Int))
    unsafe_store!(convert(Ptr{Int}, pattern_buf), pattern_val)

    execute!(queue) do list
        # Use the USM pointer (converted to ZePtr)
        append_fill!(list, pointer(dst), convert(ZePtr{Int}, pattern_buf), sizeof(Int), sizeof(src))
        append_barrier!(list)
        append_copy!(list, pointer(chk), pointer(dst), sizeof(src))
    end
    synchronize(queue)

    oneL0.free(pattern_buf)

    @test all(isequal(42), chk)

    free(dst)
end

for buf in [device_alloc(ctx, dev, 1024),
            host_alloc(ctx, 1024),
            shared_alloc(ctx, dev, 1024)]
    execute!(queue) do list
        append_prefetch!(list, pointer(buf), sizeof(buf))

        append_advise!(list, dev, pointer(buf), sizeof(buf),
                       oneL0.ZE_MEMORY_ADVICE_SET_READ_MOSTLY)
    end

    free(buf)
end

end


@testset "immediate command list" begin

# probe rather than version-gate: the reported API version is a floor, not a feature
# inventory (the Aurora LTS driver reports 1.6 while implementing these)
ilist = try
    ZeImmediateCommandList(ctx, dev, group.ordinal;
                           flags=oneL0.ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
                           mode=oneL0.ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS)
catch err
    err isa oneL0.ZeError || rethrow()
    nothing
end
if ilist === nothing
    @test_skip "driver rejects in-order immediate command lists"
else
    # NOTE: no zeCommandListIsImmediate sanity check here — that entrypoint is spec 1.9
    # and missing from older loaders (Aurora LTS reports 1.6), where the ccall would
    # fail on symbol lookup rather than with a ZeError. Immediacy is proven
    # functionally: the appends below execute without any close/execute step.

    let src = rand(Int, 1024)
        chk = zeros(Int, length(src))
        dst = device_alloc(ctx, dev, sizeof(src))

        # appends submit immediately and execute in order; host-synchronize to observe
        append_copy!(ilist, pointer(dst), pointer(src), sizeof(src))
        append_copy!(ilist, pointer(chk), pointer(dst), sizeof(src))
        synchronize(ilist)
        @test chk == src

        free(dst)
    end

    ret = execute!(ilist) do list
        @test list isa ZeImmediateCommandList
        42
    end
    @test ret == 42

    # events and barriers work on immediate lists
    pool = ZeEventPool(ctx, 1; flags=oneL0.ZE_EVENT_POOL_FLAG_HOST_VISIBLE)
    event = pool[1]
    append_barrier!(ilist, event)
    wait(event, 10_000_000_000)  # bounded: a hang here should fail, not stall the suite
    @test Base.isdone(event)

    synchronize(ilist)
end

end



@testset "residency" begin

for buf in [device_alloc(ctx, dev, 1024),
            host_alloc(ctx, 1024),
            shared_alloc(ctx, dev, 1024)]
    make_resident(ctx, dev, buf)
    evict(ctx, dev, buf)
    make_resident(ctx, dev, buf, 1024)
    evict(ctx, dev, buf, 1024)
    free(buf)
end

end

@testset "SIGSEGV handler chaining" begin

# NEO installs a SIGSEGV handler that chains to Julia's. Julia's GC makes every thread fault
# on its safepoint page at the same time, which crashed NEO before it made chaining
# thread-safe (oneAPI.jl#607, intel/compute-runtime#1009).
script = raw"""
    using oneAPI, oneAPI.oneL0
    # NEO installs its handler on the first shared allocation that gets device storage.
    # Integrated GPUs normally don't use it, and fail the allocation when forced to,
    # but the handler is installed anyway.
    try
        free(shared_alloc(context(), device(), 1024))
    catch err
        err isa oneL0.OutOfGPUMemoryError || rethrow()
    end
    Threads.@threads for i in 1:100
        x = [rand(100) for _ in 1:1000]
        GC.gc(false)
    end
"""
cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --threads=4 -e $script`
cmd = addenv(cmd, "NEOReadDebugKeys" => "1", "AllocateSharedAllocationsWithCpuAndGpuStorage" => "1")
# Only our NEO_jll build carries the fix; skip with a system driver (e.g. on Aurora, where
# preferences point NEO_jll at /usr/lib64, or on Windows, which doesn't use NEO_jll).
system_driver = !isdefined(oneL0, :NEO_jll) ||
                !startswith(oneL0.NEO_jll.libze_intel_gpu, oneL0.NEO_jll.artifact_dir)
@test success(pipeline(cmd, stdout=stdout, stderr=stderr)) skip=system_driver

end

# these tests import NEO_jll to exercise its driver, which oneAPI.jl doesn't use on Windows
isdefined(oneL0, :NEO_jll) && @testset "direct submission" begin

# NEO reads the debug keys that force direct submission when it is loaded, so oneAPI.jl can
# only set them if NEO isn't loaded yet; otherwise it warns. NEO_jll loads it itself unless
# it was built not to. Either way, the keys aren't passed on to child processes, and the GPU
# has to remain usable.
function run_direct_submission(preload::Bool)
    script = """
        import NEO_jll
        loaded = NEO_jll.libze_intel_gpu_handle != C_NULL
        if $preload
            Base.Libc.Libdl.dlopen(NEO_jll.libze_intel_gpu)
            loaded = true
        end
        using oneAPI
        oneAPI.functional() || error("oneAPI is not functional")
        forced = oneAPI.oneL0.direct_submission_forced[]
        forced == !loaded || error("direct submission forced: \$forced, NEO loaded: \$loaded")
        any(key -> haskey(ENV, key), ["NEOReadDebugKeys", "EnableDirectSubmission"]) &&
            error("NEO's debug keys were left in the environment")
        a = oneArray(Float32[1, 2])
        a .+= 1
        Array(a) == Float32[2, 3] || error("wrong result")
        print(loaded)
    """
    # the child doesn't need coverage, which on Julia 1.10 also disables package images
    # and makes it compile all of oneAPI.jl
    cmd = `$(Base.julia_cmd()) --code-coverage=none --pkgimages=yes
           --project=$(Base.active_project()) -e $script`
    # use our NEO, which the preload case loads
    cmd = addenv(cmd, "ONEAPI_DIRECT_SUBMISSION" => "1", "ZE_ENABLE_ALT_DRIVERS" => nothing,
                 "NEOReadDebugKeys" => nothing, "EnableDirectSubmission" => nothing)
    out, err = IOBuffer(), IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout=out, stderr=err))
    log = String(take!(err))
    success(proc) || (print(stderr, log); error("direct submission test process failed"))
    loaded = parse(Bool, String(take!(out)))
    return loaded, occursin("NEO driver has already been loaded", log)
end

loaded, warned = run_direct_submission(false)
@test warned == loaded

loaded, warned = run_direct_submission(true)
@test loaded && warned

end

@testset "inference" begin
    # `@inferred` would compare with the concrete type of the result, which has a length
    T = only(Base.return_types(d -> oneL0.compute_properties(d).subGroupSizes, (typeof(dev),)))
    @test T !== Union{} && T <: Tuple{Vararg{Int}}
end

const reclaim_count = Ref(0)
count_reclaim() = (reclaim_count[] += 1; nothing)

@testset "reclaim callbacks" begin
    oneL0.register_reclaim_callback!(count_reclaim)
    oneL0.register_reclaim_callback!(count_reclaim)    # only registered once
    try
        oneL0._run_reclaim_callbacks()
        @test reclaim_count[] == 1
    finally
        filter!(entry -> first(entry) !== count_reclaim, oneL0._reclaim_callbacks)
    end

    # errors are reported, and don't keep other callbacks from being called. (in a subprocess,
    # as the report can't be captured in this one)
    script = """
        using oneAPI
        using oneAPI: oneL0
        oneL0.register_reclaim_callback!(() -> error("reclaiming failed"))
        oneL0.register_reclaim_callback!(() -> println("still called"))
        oneL0._run_reclaim_callbacks()
    """
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e $script`
    err = IOBuffer()
    @test read(pipeline(cmd; stderr=err), String) == "still called\n"
    err = String(take!(err))
    @test occursin("Error while reclaiming memory", err)
    @test occursin("reclaiming failed", err)
end
