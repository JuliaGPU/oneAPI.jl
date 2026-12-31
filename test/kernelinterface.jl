import KernelInterface
import KernelInterface as KI

include(joinpath(dirname(pathof(KernelInterface)), "..", "test", "testsuite.jl"))

# synchronizing every submission makes a launch wait for the device, so the timing check that
# an event wait is ordered after earlier work can't distinguish a missing wait
skip_tests = oneL0.sync_each_submission() ? Set(["Events"]) : Set{String}()
Testsuite.testsuite(oneAPIBackend(), oneArray; skip_tests)

function ki_subgroup_kernel(num, sizes, max, id, lane)
    l = KI.get_local_id()
    s = KI.get_local_size()
    i = l.x + (l.y - 1) * s.x
    @inbounds begin
        num[i] = KI.get_num_sub_groups()
        sizes[i] = KI.get_sub_group_size()
        max[i] = KI.get_max_sub_group_size()
        id[i] = KI.get_sub_group_id()
        lane[i] = KI.get_sub_group_local_id()
    end
    return
end

# KernelInterface leaves the formation of sub-groups unspecified; Intel GPUs form them from
# consecutive linear work-item indices
@testset "partial sub-groups" begin
    backend = oneAPIBackend()
    @test KI.supports_subgroups(backend)
    # kernels that don't request a width are compiled for the first one offered
    width = first(KI.sub_group_sizes(backend))

    # a (width+1)x2 work-group is made up of 3 sub-groups, the last one only partially filled
    workgroupsize = (width + 1, 2)
    n = prod(workgroupsize)
    num, sizes, max, id, lane = (oneArray{UInt32}(undef, n) for _ in 1:5)
    KI.@launch backend workgroupsize=workgroupsize ki_subgroup_kernel(num, sizes, max, id, lane)
    @test all(==(3), Array(num))
    @test all(==(width), Array(max))
    @test Array(sizes) == [i < 2width ? width : 2 for i in 0:n-1]
    @test Array(id) == [div(i, width) + 1 for i in 0:n-1]
    @test Array(lane) == [rem(i, width) + 1 for i in 0:n-1]
end

@testset "requested sub-group sizes" begin
    backend = oneAPIBackend()
    sizes = KI.sub_group_sizes(backend)
    @test !isempty(sizes)
    @test all(<=(64), sizes)
    @test allunique(sizes)
    @test issubset(sizes, oneL0.compute_properties(device()).subGroupSizes)

    # every width offered is the one the kernel runs at
    for width in sizes
        n = 2 * width
        num, sg_sizes, max, id, lane = (oneArray{UInt32}(undef, n) for _ in 1:5)
        KI.@launch backend workgroupsize=n sub_group_size=width ki_subgroup_kernel(num, sg_sizes, max, id, lane)
        @test all(==(width), Array(max))
        @test Array(lane) == [rem(i, width) + 1 for i in 0:n-1]
    end

    # requesting the width that kernels are compiled for anyway reuses the kernel
    args = Tuple(oneArray{UInt32}(undef, 1) for _ in 1:5)
    default = KI.@launch backend launch=false ki_subgroup_kernel(args...)
    requested = KI.@launch backend launch=false sub_group_size=Int32(first(sizes)) ki_subgroup_kernel(args...)
    @test requested.kern.host.fun === default.kern.host.fun

    # widths the device doesn't offer are rejected
    for width in (1, 3, 128)
        @test_throws ArgumentError KI.@launch backend launch=false sub_group_size=width ki_subgroup_kernel(args...)
    end
end

function ki_fill!(A)
    i = KI.get_global_id().x
    if i <= length(A)
        @inbounds A[i] = i
    end
    return
end

@testset "launch keywords" begin
    A = oneAPI.zeros(Int, 4)
    kernel = KI.@launch oneAPIBackend() launch=false ki_fill!(A)

    # oneAPI's launch options are passed on
    kernel(A; ndrange=4, queue=oneAPI.global_stream(oneAPI.context(), oneAPI.device()))
    @test Array(A) == 1:4

    # but not ones that would override the launch geometry
    @test_throws ArgumentError kernel(A; ndrange=4, items=8)
    @test_throws ArgumentError kernel(A; ndrange=4, groups=2)
end

@testset "versioninfo" begin
    @test occursin("oneAPI.jl", sprint(KI.versioninfo, oneAPIBackend()))
end

@inline spill_step(acc::NTuple{N}, x) where {N} =
    ntuple(k -> muladd(acc[k], x, acc[mod1(k + 1, N)]), Val(N))

# keeps `N` values live across the loop, which spills at SIMD32 on Xe-LP and Xe-HPG for N=32
function ki_spill_kernel(out, widths, x, ::Val{N}) where {N}
    i = KI.get_global_id().x
    acc = ntuple(k -> @inbounds(x[k]) * i, Val(N))
    for j in eachindex(x)
        acc = spill_step(acc, @inbounds(x[j]))
    end
    @inbounds out[i] = sum(acc)
    @inbounds widths[i] = KI.get_max_sub_group_size()
    return
end

@testset "narrower sub-groups for spilling kernels" begin
    backend = oneAPIBackend()
    width = first(KI.sub_group_sizes(backend))
    x = oneArray(rand(Float32, 64) ./ 2)
    out = oneArray{Float32}(undef, 256)
    widths = oneArray{Int}(undef, 256)
    simd(kernel::KI.Kernel) = oneL0.properties(kernel.kern.host.fun).maxSubgroupSize
    spill(kernel::KI.Kernel) = oneL0.spill_mem_size(kernel.kern.host.fun)
    function run(kernel, args...)
        kernel(args...; workgroupsize = 64, ndrange = length(out))
        return Array(out), Array(widths)
    end

    # the narrower kernel isn't used if it would be limited to smaller work-groups
    @test oneAPI.narrow_kernel_fits(1024, 1024)
    @test oneAPI.narrow_kernel_fits(512, 1024)
    @test !oneAPI.narrow_kernel_fits(1024, 512)
    @test !oneAPI.narrow_kernel_fits(missing, 1024)
    @test !oneAPI.narrow_kernel_fits(1024, missing)

    if width > 16 && 16 in KI.sub_group_sizes(backend)
        args = (out, widths, x, Val(32))
        requested = KI.@launch backend launch=false sub_group_size=width ki_spill_kernel(args...)
        if spill(requested) > 0
            # a kernel that doesn't request a width is compiled for 16 when it spills, unless
            # that doesn't help or limits it to smaller work-groups (not the case on DG2)
            narrow = KI.@launch backend launch=false sub_group_size=16 ki_spill_kernel(args...)
            max_group_size(kernel) = oneL0.max_group_size(kernel.kern.host.fun)
            expected = spill(narrow) < spill(requested) &&
                       oneAPI.narrow_kernel_fits(max_group_size(requested),
                                                 max_group_size(narrow)) ? 16 : width
            kernel = KI.@launch backend launch=false ki_spill_kernel(args...)
            @test simd(kernel) == expected
            want, got_widths = run(kernel, args...)
            @test all(==(expected), got_widths)

            # while one that requests the width keeps it
            @test simd(requested) == width
            got, got_widths = run(requested, args...)
            @test all(==(width), got_widths)
            @test got ≈ want
        else
            @test_skip "ki_spill_kernel doesn't spill at a sub-group size of $width"
        end

        # as does a kernel that doesn't spill
        args = (out, widths, x, Val(2))
        kernel = KI.@launch backend launch=false ki_spill_kernel(args...)
        @test spill(kernel) == 0
        @test simd(kernel) == width
        _, got_widths = run(kernel, args...)
        @test all(==(width), got_widths)
    else
        @test_skip "the device has no sub-group size of 16 narrower than $width"
    end
end
