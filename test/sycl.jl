using oneAPI.oneL0, oneAPI.SYCL

@test sycl_platform() isa syclPlatform

ze_dev = device()
sycl_dev = sycl_device(ze_dev)
@test sycl_dev isa syclDevice

ze_ctx = context()
sycl_ctx = sycl_context(ze_ctx, ze_dev)
@test sycl_ctx isa syclContext

ze_queue = global_queue(ze_ctx, ze_dev)
@test sycl_queue(ze_queue) isa syclQueue

# SYCL's v2 Level Zero adapter, the default on Xe2 and newer GPUs, only wraps immediate
# command lists. It is selected when SYCL loads, so force it in a new process.
@testset "v2 adapter" begin
    script = """
        using oneAPI, LinearAlgebra
        A = oneArray(rand(Float32, 8, 8))
        B = oneArray(rand(Float32, 8, 8))
        @assert Array(A * B) ≈ Array(A) * Array(B)
        """
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e $script`
    cmd = addenv(cmd, "SYCL_UR_USE_LEVEL_ZERO_V2" => "1")
    @test success(pipeline(cmd; stdout, stderr))
end

# on the LTS stack, freeing memory first waits for every stream, companion queue included
@testset "free on the LTS stack" begin
    script = """
        using oneAPI
        global_queue(context(), device())
        oneAPI.unsafe_free!(oneArray{UInt8}(undef, 2 << 20))
        """
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e $script`
    cmd = addenv(cmd, "ONEAPI_LTS" => "1")
    @test success(pipeline(cmd; stdout, stderr))
end

ze_event_pool = ZeEventPool(ze_ctx, 1, ze_dev)
ze_event = ze_event_pool[1]
sycl_event = oneAPI.SYCL.syclEvent(sycl_ctx, ze_event)
