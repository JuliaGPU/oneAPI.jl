using Test, oneAPI, Serialization
using oneAPI: GPUCompiler

function prebuilt_increment(a)
    a[oneAPI.get_global_id()] += 1f0
    nothing
end
function prebuilt_width(a)
    a[oneAPI.get_global_id()] = oneAPI.get_sub_group_size()
    nothing
end
function prebuilt_large(a, values)
    for x in values
        a[1] += x
    end
    nothing
end
function prebuilt_double(a)
    a[1] += 1.0
    nothing
end
@noinline prebuilt_union(cond::Bool, value::Int32) = cond ? value : 1.5f0
function prebuilt_relocate(out, cond::Bool, value::Int32)
    x = prebuilt_union(cond, value)
    @inbounds out[1] = x isa Float32 ? x : 0f0
    nothing
end
prebuilt_throw() = throw(DomainError(0))
function prebuilt_half(a)
    a[1] += Float16(1)
    nothing
end
function prebuilt_atomic(a)
    oneAPI.atomic_add!(pointer(a), Int64(1))
    nothing
end
function prebuild_test(f, tt, kw=(;))
    GPUCompiler.prebuild(oneAPI.KernelLinker{typeof(kw)}, typeof(f), tt,
        Tuple{oneAPI.ZeContext,oneAPI.ZeDevice,typeof(kw)})
end
function load_test(images, kw=(;))
    linked = GPUCompiler.load_prebuilt(images, (context(), device(), kw))
    linked.fun, linked.spill
end
# Set preferences in a temporary environment in front of the load path, so that the test
# project's LocalPreferences.toml, which other test workers read, is never written.
function with_prebuilt_preferences(f; kwargs...)
    mktempdir() do dir
        write(joinpath(dir, "Project.toml"), "[extras]\noneAPI = \"$(Base.PkgId(oneAPI).uuid)\"\n")
        oneAPI.Preferences.set_preferences!(joinpath(dir, "LocalPreferences.toml"), "oneAPI",
                                            (string(k) => v for (k,v) in pairs(kwargs))...)
        pushfirst!(LOAD_PATH, dir)
        try
            f()
        finally
            filter!(!=(dir), LOAD_PATH)
        end
    end
end
function validate_images(variants)
    for kernel in variants
        mktemp() do path, io
            write(io, kernel.spirv)
            close(io)
            @test success(`$(oneAPI.SPIRV_Tools_jll.spirv_val()) $path`)
        end
    end
end

@testset "prebuilt kernels" begin
    tt = Tuple{oneAPI.oneDeviceVector{Float32,oneAPI.AS.CrossWorkgroup}}
    variants = prebuild_test(prebuilt_increment, tt)
    @test variants isa GPUCompiler.prebuilt_type(oneAPI.KernelLinker{NamedTuple{(),Tuple{}}})
    validate_images(variants)
    variants = prebuild_test(prebuilt_increment, tt, (; always_inline=false, sub_group_size=32))
    validate_images(variants)
    restored = deserialize(IOBuffer(let io = IOBuffer(); serialize(io, variants); take!(io) end))
    @test [k.spirv for k in restored] == [k.spirv for k in variants]
    @test [length(k.exception_sites) for k in restored] == [length(k.exception_sites) for k in variants]
    large_tt = Tuple{oneAPI.oneDeviceVector{Float32,oneAPI.AS.CrossWorkgroup},NTuple{300,Float32}}
    large_images = prebuild_test(prebuilt_large, large_tt)
    validate_images(large_images)
    relocate_tt = Tuple{oneAPI.oneDeviceVector{Float32,oneAPI.AS.CrossWorkgroup},Bool,Int32}
    relocated = prebuild_test(prebuilt_relocate, relocate_tt)
    @test !isempty(only(relocated).relocations)
    exceptions = prebuild_test(prebuilt_throw, Tuple{})
    @test !isempty(only(exceptions).exception_sites)
    validate_images(relocated)
    validate_images(exceptions)
    io = IOBuffer()
    serialize(io, (relocated, exceptions))
    seekstart(io)
    relocated_copy, exceptions_copy = deserialize(io)
    @test length(only(relocated_copy).relocations.table) == length(only(relocated).relocations.table)
    @test length(only(exceptions_copy).exception_sites) == length(only(exceptions).exception_sites)
    if !oneAPI.prebuilt_target().supports_fp64
        @test_throws GPUCompiler.InvalidIRError prebuild_test(prebuilt_double,
            Tuple{oneAPI.oneDeviceVector{Float64,oneAPI.AS.CrossWorkgroup}})
    end
    if !oneAPI.prebuilt_target().supports_fp16
        @test_throws GPUCompiler.InvalidIRError prebuild_test(prebuilt_half,
            Tuple{oneAPI.oneDeviceVector{Float16,oneAPI.AS.CrossWorkgroup}})
    else
        half_images = prebuild_test(prebuilt_half,
            Tuple{oneAPI.oneDeviceVector{Float16,oneAPI.AS.CrossWorkgroup}})
        @test all(k -> k.fp16, half_images)
        validate_images(half_images)
    end
    if !oneAPI.prebuilt_target().atomics.int64
        @test_throws GPUCompiler.InvalidIRError prebuild_test(prebuilt_atomic,
            Tuple{oneAPI.oneDeviceVector{Int64,oneAPI.AS.CrossWorkgroup}})
    end
    for kw in ((; name="test"), (; debug_level=1), (; kernel=true), (; misspelled=true))
        @test_throws ArgumentError prebuild_test(prebuilt_increment, tt, kw)
    end
    for name in (:prebuilt_fp16, :prebuilt_fp64, :prebuilt_int64_atomics)
        with_prebuilt_preferences(; name => "invalid") do
            @test_throws ArgumentError oneAPI.prebuilt_target()
        end
    end
    with_prebuilt_preferences(; prebuilt_fp16=true, prebuilt_fp64=true, prebuilt_int64_atomics=true) do
        # Allowing a feature must not make a kernel that doesn't use it require it.
        float_images = prebuild_test(prebuilt_increment, tt)
        @test all(k -> !k.fp16 && !k.fp64 && !k.int64_atomics, float_images)
        validate_images(float_images)
        for (f,T,feature) in ((prebuilt_half,Float16,:fp16), (prebuilt_double,Float64,:fp64),
                              (prebuilt_atomic,Int64,:int64_atomics))
            images = prebuild_test(f, Tuple{oneAPI.oneDeviceVector{T,oneAPI.AS.CrossWorkgroup}})
            @test all(k -> getproperty(k, feature), images)
            validate_images(images)
        end
    end

    if oneAPI.functional()
        for always_inline in (false, true), register_file in (:default, :large, :auto)
            a = oneArray(zeros(Float32, 4))
            kw = (; always_inline, register_file)
            images = prebuild_test(prebuilt_increment, tt, kw)
            fun, spill = load_test(images, kw)
            @test GPUCompiler.load_prebuilt(images, (context(), device(), kw)).fun === fun
            kernel = oneAPI.HostKernel{typeof(prebuilt_increment),tt}(prebuilt_increment, fun, nothing, spill)
            kernel(a; items=1, groups=4)
            @test Array(a) == ones(Float32, 4)
        end
        # Exercise both argument budgets, including explicit through-memory arguments.
        for image in large_images
            a = oneArray(zeros(Float32, 1))
            fun, spill = load_test([image])
            kernel = oneAPI.HostKernel{typeof(prebuilt_large),large_tt}(prebuilt_large, fun, nothing, spill)
            kernel(a, ntuple(_ -> 1f0, 300); items=1, groups=1)
            @test Array(a) == [300f0]
        end
        # Resolve Julia value addresses in the loading session, rather than the build.
        relocate_tt = Tuple{oneAPI.oneDeviceVector{Float32,oneAPI.AS.CrossWorkgroup},Bool,Int32}
        relocated = prebuild_test(prebuilt_relocate, relocate_tt)
        fun, spill = load_test(relocated)
        kernel = oneAPI.HostKernel{typeof(prebuilt_relocate),relocate_tt}(prebuilt_relocate, fun, nothing, spill)
        a = oneArray(zeros(Float32, 1))
        kernel(a, false, Int32(7); items=1, groups=1)
        @test Array(a) == [1.5f0]
        kernel(a, true, Int32(7); items=1, groups=1)
        @test Array(a) == [0f0]
        tt_width = Tuple{oneAPI.oneDeviceVector{Int32,oneAPI.AS.CrossWorkgroup}}
        images = prebuild_test(prebuilt_width, tt_width, (; sub_group_size=32))
        for width in (8,16,32)
            width in oneAPI.oneL0.compute_properties(device()).subGroupSizes || continue
            kw = (; sub_group_size=width)
            fun, spill = load_test(images, kw)
            kernel = oneAPI.HostKernel{typeof(prebuilt_width),tt_width}(prebuilt_width, fun, nothing, spill)
            a = oneArray(zeros(Int32, 32))
            kernel(a; items=32, groups=1)
            @test all(==(width), Array(a))
        end
        @test_throws ArgumentError GPUCompiler.load_prebuilt(images,
            (context(), device(), (; sub_group_size=-1)))
        @test_throws ArgumentError GPUCompiler.load_prebuilt(images,
            (context(), device(), (; sub_group_size=32, register_file=:invalid)))
        # Last: reporting an exception may leave the stream in an error state.
        images = prebuild_test(prebuilt_throw, Tuple{})
        fun, spill = load_test(images)
        kernel = oneAPI.HostKernel{typeof(prebuilt_throw),Tuple{}}(prebuilt_throw, fun, nothing, spill)
        kernel(; items=1, groups=1)
        @test_throws oneAPI.KernelException synchronize()
    else
        @info "No Intel GPU: prebuilt launch checks skipped"
    end
end
