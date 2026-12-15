using oneAPI: GPUCompiler, SPIRVCompilerTarget, CompilerConfig, oneAPICompilerParams

const MATRIX_EXT = "SPV_INTEL_subgroup_matrix_multiply_accumulate"
const MATRIX_OP = "OpSubgroupMatrixMultiplyAccumulateINTEL"

# Sub-group `t` computes D[:, :, t] = C[:, :, t] + A[:, :, t] * B[:, :, t], where lane `l`
# passes column `l` of each matrix.
function matrix_mad_kernel(d, a, b, c)
    l = get_sub_group_local_id()
    t = get_sub_group_id()
    av = ntuple(r -> VecElement(reinterpret(Int16, @inbounds a[r, l, t])), Val(8))
    bv = ntuple(Val(8)) do i
        lo = reinterpret(UInt16, @inbounds b[2i - 1, l, t])
        hi = reinterpret(UInt16, @inbounds b[2i, l, t])
        VecElement((UInt32(lo) | UInt32(hi) << 16) % Int32)
    end
    cv = ntuple(r -> VecElement(@inbounds c[r, l, t]), Val(8))
    dv = oneAPI.sub_group_f16_f16_matrix_mad_k16(av, bv, cv)
    for r in 1:8
        @inbounds d[r, l, t] = dv[r].value
    end
    return
end
const MatrixArgs = Tuple{oneDeviceArray{Float32, 3, 1}, oneDeviceArray{Float16, 3, 1},
                         oneDeviceArray{Float16, 3, 1}, oneDeviceArray{Float32, 3, 1}}

function plain_kernel(d)
    @inbounds d[get_sub_group_local_id()] = get_sub_group_size()
    return
end
const PlainArgs = Tuple{oneDeviceVector{UInt32, 1}}

# Use the launch path up to the SPIR-V cache. Building a Level Zero module from a
# synthetic target could abort the process in IGC.
function spirv_asm(f, tt, config)
    job = GPUCompiler.CompilerJob(oneAPI.methodinstance(typeof(f), tt), config)
    return GPUCompiler.spirv_disassemble(oneAPI.compile_or_lookup(job).image)
end

# the message of the error that compiling `f` throws, or `nothing`
function compile_error(f, tt, config)
    try
        spirv_asm(f, tt, config)
        nothing
    catch err
        sprint(showerror, err)
    end
end

# a configuration that doesn't depend on the device (cf. src/compiler/precompile.jl)
function synthetic_config(; backend, extensions, sub_group_size)
    target = SPIRVCompilerTarget(; backend, validate = true,
                                   extensions = join(map(ext -> "+$ext", extensions), ","),
                                   supports_fp16 = true, supports_fp64 = false,
                                   supports_generic_pointers = true, driver = :intel)
    CompilerConfig(target, oneAPICompilerParams(; sub_group_size); kernel = true,
                   name = nothing, always_inline = false)
end

# the instructions of a disassembled module, by result id
spirv_defs(asm) = Dict(m[1] => m[2] for m in eachmatch(r"^\s*(%\S+) = (.+)$"m, asm))

dev = device()
sizes = oneL0.compute_properties(dev).subGroupSizes
shapes = oneAPI.subgroup_matrix_shapes(dev, Float16, Float32)
ip = oneL0.ip_version(dev)
driver = oneL0.properties(dev.driver).driverVersion
@info "Sub-group matrix shapes on $(oneL0.properties(dev).name)" ip driver sizes shapes

@testset "admission" begin
    ipv(arch, release) = UInt32(arch) << 22 | UInt32(release) << 14 | UInt32(4)
    pvc, dg2, iris, xe2 = ipv(12, 60), ipv(12, 55), ipv(12, 0), ipv(20, 1)
    floor, newer, older = v"1.3.39758", v"1.6.40734", v"1.3.33276"
    admitted(; lts = false, bundled = true, ip = pvc, driver = floor, sizes = (16, 32)) =
        oneAPI._subgroup_matrix_shapes(lts, bundled, ip, driver, sizes)

    @test admitted() == ((8, 16, 16),)
    @test admitted(driver = newer) == ((8, 16, 16),)
    @test admitted(driver = older) == ()
    @test admitted(lts = true) == ()
    @test admitted(bundled = false) == ()
    @test admitted(ip = nothing) == ()
    @test admitted(ip = dg2, sizes = (8, 16, 32)) == ()   # DPAS, but at SIMD8
    @test admitted(ip = iris, sizes = (8, 16, 32)) == ()
    @test admitted(ip = xe2) == ()                        # not tested yet
    @test admitted(sizes = (32,)) == ()

    # decided by the first initialization, from the libraries the loader was pointed at
    @test oneL0.bundled_driver[] isa Bool
    @test oneL0.bundled_driver[] == oneL0.uses_bundled_stack()
    @test shapes == oneAPI._subgroup_matrix_shapes(oneL0.LTS[], oneL0.bundled_driver[], ip,
                                                   driver, sizes)

    # JLL path preferences can point the products elsewhere
    @test oneL0.in_artifact_dir("/depot/artifacts/abc/lib/libigc.so", "/depot/artifacts/abc")
    @test oneL0.in_artifact_dir("/depot/artifacts/abc/lib/libigc.so", "/depot/artifacts/abc/")
    @test !oneL0.in_artifact_dir("/depot/artifacts/abcd/lib/libigc.so", "/depot/artifacts/abc")
    @test !oneL0.in_artifact_dir("/usr/lib/libigc.so", "/depot/artifacts/abc")
    @test !oneL0.in_artifact_dir("/depot/artifacts/abc/../x/libigc.so", "/depot/artifacts/abc")
    @test oneAPI.subgroup_matrix_shapes(dev, Float32, Float32) == ()
    @test oneAPI.subgroup_matrix_shapes(dev, Int8, Int32) == ()
    @test oneAPI.subgroup_matrix_shapes(dev, Float16, Float16) == ()
end

@testset "extension decision" begin
    base = ["SPV_EXT_relaxed_printf_string_address_space", "SPV_KHR_bfloat16"]
    decide(shapes, width) = oneAPI._subgroup_matrix_extension!(copy(base), shapes, width)
    @test decide(((8, 16, 16),), 16) == [base; MATRIX_EXT]
    for width in (nothing, 8, 32)
        @test decide(((8, 16, 16),), width) == base
    end
    @test decide((), 16) == base
end

@testset "extensions" begin
    exts(config) = split(config.target.extensions, ',')
    default = exts(oneAPI.compiler_config(dev))
    @test "+SPV_EXT_relaxed_printf_string_address_space" in default
    @test ("+SPV_KHR_bfloat16" in default) == oneAPI._driver_supports_bfloat16_spirv(dev)
    @test !("+$MATRIX_EXT" in default)
    for width in sizes
        config = oneAPI.compiler_config(dev; sub_group_size = width)
        allowed = any(shape -> shape[2] == width, shapes)
        @test exts(config) == (allowed ? [default; "+$MATRIX_EXT"] : default)
        @test config.target.atomics == oneAPI.compiler_config(dev).target.atomics
    end
end

@testset "SPIR-V ($backend)" for backend in (:llvm, :khronos)
    with = synthetic_config(; backend, extensions = [MATRIX_EXT], sub_group_size = 16)

    asm = spirv_asm(matrix_mad_kernel, MatrixArgs, with)
    @test occursin("OpCapability SubgroupMatrixMultiplyAccumulateINTEL", asm)
    @test occursin("OpExtension \"$MATRIX_EXT\"", asm)
    @test occursin(r"OpExecutionMode %\S+ SubgroupSize 16$"m, asm)
    op = Regex("= $MATRIX_OP (%\\S+) (%\\S+) %\\S+ %\\S+ %\\S+ (.*)\$", "m")
    m = only(collect(eachmatch(op, asm)))
    result_type, k, operands = m.captures
    defs = spirv_defs(asm)
    elt = match(r"^OpTypeVector (%\S+) 8$", defs[result_type])
    @test elt !== nothing && defs[elt[1]] == "OpTypeFloat 32"
    @test occursin(r"^OpConstant %\S+ 16$", defs[k])
    @test issetequal(split(operands, '|'),
                     ["MatrixAPackedFloat16INTEL", "MatrixBPackedFloat16INTEL"])

    # permitting the extension doesn't declare it in modules that don't use the instruction
    asm = spirv_asm(plain_kernel, PlainArgs, with)
    @test occursin(r"OpExecutionMode %\S+ SubgroupSize 16$"m, asm)
    @test !occursin(MATRIX_EXT, asm)
    @test !occursin("SubgroupMatrixMultiplyAccumulateINTEL", asm)

    # Changing just the width must give plain_kernel its own image.
    default = synthetic_config(; backend, extensions = [MATRIX_EXT], sub_group_size = nothing)
    @test !occursin(r"OpExecutionMode %\S+ SubgroupSize ", spirv_asm(plain_kernel, PlainArgs, default))
    @test spirv_asm(plain_kernel, PlainArgs, with) == asm

    # Changing just the extensions must reject the same kernel at the same width,
    # even with the enabled variant in the cache.
    without = synthetic_config(; backend, extensions = String[], sub_group_size = 16)
    msg = compile_error(matrix_mad_kernel, MatrixArgs, without)
    @test msg !== nothing && occursin(MATRIX_EXT, msg)
end

# on this device, only kernels that request the width of a shape can use the instruction
@testset "device configurations" begin
    default = compile_error(matrix_mad_kernel, MatrixArgs, oneAPI.compiler_config(dev))
    @test default !== nothing && occursin(MATRIX_EXT, default)
    for width in sizes
        any(shape -> shape[2] == width, shapes) && continue
        msg = compile_error(matrix_mad_kernel, MatrixArgs,
                            oneAPI.compiler_config(dev; sub_group_size = width))
        @test msg !== nothing && occursin(MATRIX_EXT, msg)
    end
    if !isempty(shapes)
        config = oneAPI.compiler_config(dev; sub_group_size = 16, validate = true)
        @test occursin(MATRIX_OP, spirv_asm(matrix_mad_kernel, MatrixArgs, config))
        @test !occursin(MATRIX_EXT, spirv_asm(plain_kernel, PlainArgs, config))
    end
end

# IGC can abort the process on modules with the instruction it can't compile, so only build
# and run them where the shape is admitted
if (8, 16, 16) in shapes
    @testset "execution with $tiles sub-group(s)" for tiles in (1, 2)
        # no value repeats within A, B or C, so that permuting rows, lanes, K terms or tiles
        # changes the result, and all are small integers, so that the result is exact
        A = Float16[(r-1) + 8(k-1) + 128(t-1) for r in 1:8, k in 1:16, t in 1:tiles]
        B = Float16[k + 16(n-1) + 256(t-1) for k in 1:16, n in 1:16, t in 1:tiles]
        C = Float32[-1000r - n - 100_000(t-1) for r in 1:8, n in 1:16, t in 1:tiles]
        d = oneArray{Float32}(undef, 8, 16, tiles)
        @oneapi items=16*tiles sub_group_size=16 matrix_mad_kernel(
            d, oneArray(A), oneArray(B), oneArray(C))
        expected = similar(C)
        for t in 1:tiles
            expected[:, :, t] = C[:, :, t] + Float32.(A[:, :, t]) * Float32.(B[:, :, t])
        end
        @test Array(d) == expected
    end
else
    @test_skip "sub-group matrix multiply-accumulate execution (not admitted on this device)"
end
