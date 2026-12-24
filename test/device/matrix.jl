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

# The forms of the instruction, for M = 8, 4, 2 and 1: the function, the types of the inputs
# and the accumulator (BFloat16 as `:bf16`, as it isn't a type on every Julia version), the
# registers of A, B and C, K, and the operands.
const PACKED_F16 = ["MatrixAPackedFloat16INTEL", "MatrixBPackedFloat16INTEL"]
const PACKED_BF16 = ["MatrixAPackedBFloat16INTEL", "MatrixBPackedBFloat16INTEL"]
const PACKED_INT8 = ["MatrixAPackedInt8INTEL", "MatrixBPackedInt8INTEL"]
const FORMS = [
    (oneAPI.sub_group_f16_f16_matrix_mad_k16, Float16, Float32, Int16, Int32, Float32, 16,
     PACKED_F16),
    (oneAPI.sub_group_f16_f16_matrix_mad_k16, Float16, Float16, Int16, Int32, Float16, 16,
     PACKED_F16),
    (oneAPI.sub_group_bf16_bf16_matrix_mad_k16, :bf16, Float32, Int16, Int32, Float32, 16,
     PACKED_BF16),
    (oneAPI.sub_group_bf16_bf16_matrix_mad_k16, :bf16, :bf16, Int16, Int32, Int16, 16,
     [PACKED_BF16; "MatrixCBFloat16INTEL"; "MatrixResultBFloat16INTEL"]),
    (oneAPI.sub_group_i8_i8_matrix_mad_k32, Int8, Int32, Int16, Int32, Int32, 32,
     [PACKED_INT8; "MatrixASignedComponentsINTEL"; "MatrixBSignedComponentsINTEL"]),
    (oneAPI.sub_group_u8_u8_matrix_mad_k32, UInt8, Int32, UInt16, UInt32, Int32, 32,
     PACKED_INT8),
]

# Sub-group `t` computes D[:, :, t] = C[:, :, t] + Σ_s A[s] * B[s] with any form, where
# `a[:, l, s, t]`, `b[:, l, s, t]` and `c[:, l, t]` hold the registers of lane `l`.
@inline register(x, ::Val{1}, i...) = @inbounds x[1, i...]
@inline register(x, ::Val{n}, i...) where {n} =
    ntuple(e -> VecElement(@inbounds x[e, i...]), Val(n))
function forms_kernel(f, d, a, b, c, ::Val{m}, ::Val{steps}) where {m, steps}
    l, t = get_sub_group_local_id(), get_sub_group_id()
    acc = register(c, Val(m), l, t)
    for s in 1:steps
        acc = f(register(a, Val(m), l, s, t), register(b, Val(8), l, s, t), acc)
    end
    for (r, x) in enumerate(acc isa Tuple ? map(e -> e.value, acc) : (acc,))
        @inbounds d[r, l, t] = x
    end
    return
end
forms_args(f, RA, RB, RC, M, steps) =
    Tuple{typeof(f), oneDeviceArray{RC, 3, 1}, oneDeviceArray{RA, 4, 1},
          oneDeviceArray{RB, 4, 1}, oneDeviceArray{RC, 3, 1}, Val{M}, Val{steps}}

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

# the only matrix instruction of a disassembled module: the definition of the element type
# of its result, the number of elements, the definition of K, and the operands
function matrix_instruction(asm)
    op = Regex("= $MATRIX_OP (%\\S+) (%\\S+) %\\S+ %\\S+ %\\S+ (.*)\$", "m")
    result_type, k, operands = only(collect(eachmatch(op, asm))).captures
    defs = spirv_defs(asm)
    vec = match(r"^OpTypeVector (%\S+) (\d+)$", defs[result_type])
    elt, n = vec === nothing ? (defs[result_type], 1) : (defs[vec[1]], parse(Int, vec[2]))
    return elt, n, defs[k], split(operands, '|')
end

dev = device()
sizes = oneL0.compute_properties(dev).subGroupSizes
shapes = oneAPI.subgroup_matrix_shapes(dev, Float16, Float32)
ip = oneL0.ip_version(dev)
driver = oneL0.properties(dev.driver).driverVersion
@info "Sub-group matrix shapes on $(oneL0.properties(dev).name)" ip driver sizes shapes

@testset "admission" begin
    ipv(arch, release) = UInt32(arch) << 22 | UInt32(release) << 14 | UInt32(4)
    pvc, dg2, iris, xe2 = ipv(12, 60), ipv(12, 55), ipv(12, 0), ipv(20, 1)
    admitted(; lts = false, ip = pvc, driver = v"1.3.33578", sizes = (16, 32)) =
        oneAPI._subgroup_matrix_widths(lts, ip, driver, sizes)

    @test admitted() == (16,)
    @test admitted(lts = true) == ()
    @test admitted(driver = v"1.3.39758") == (16,)
    @test admitted(driver = v"1.6.40734") == (16,)
    @test admitted(driver = v"1.3.33577") == ()
    @test admitted(ip = nothing) == ()
    @test admitted(ip = dg2, sizes = (8, 16, 32)) == ()   # DPAS, but at SIMD8
    @test admitted(ip = iris, sizes = (8, 16, 32)) == ()
    @test admitted(ip = xe2) == ()                        # not tested yet
    @test admitted(sizes = (32,)) == ()

    widths = Sys.islinux() ? admitted(; lts = oneL0.LTS[], ip, driver, sizes) : ()
    @test oneAPI._subgroup_matrix_widths(dev) == widths
end

@testset "query" begin
    # on an admitted device, i.e., one with the instruction at a width of 16
    query(TA, TC) = oneAPI._subgroup_matrix_shapes((16,), TA, TC)
    expected(K) = ((8, 16, K), (4, 16, K), (2, 16, K), (1, 16, K))
    @test query(Float16, Float32) == expected(16)
    @test query(Float16, Float16) == expected(16)
    @test query(Int8, Int32) == expected(32)
    @test query(UInt8, Int32) == expected(32)
    if isdefined(Core, :BFloat16)
        @test query(Core.BFloat16, Float32) == expected(16)
        @test query(Core.BFloat16, Core.BFloat16) == expected(16)
        @test query(Core.BFloat16, Float16) == ()
    end
    for (TA, TC) in ((Float32, Float32), (Float16, Int32), (Int8, Int8), (Int8, Float32),
                     (UInt8, UInt32), (Int16, Int32), (Union{}, Float32),
                     (Union{Int8, UInt8}, Int32), (AbstractFloat, Float32), (Float16, Real))
        @test query(TA, TC) == ()
    end
    @test oneAPI._subgroup_matrix_shapes((), Float16, Float32) == ()

    # on this device
    for (TA, TC) in ((Float16, Float32), (Float16, Float16), (Int8, Int32), (UInt8, Int32))
        @test oneAPI.subgroup_matrix_shapes(dev, TA, TC) ==
              oneAPI._subgroup_matrix_shapes(oneAPI._subgroup_matrix_widths(dev), TA, TC)
    end
end

@testset "extension decision" begin
    base = ["SPV_EXT_relaxed_printf_string_address_space", "SPV_KHR_bfloat16"]
    decide(widths, width) = oneAPI._subgroup_matrix_extension!(copy(base), widths, width)
    @test decide((16,), 16) == [base; MATRIX_EXT]
    for width in (nothing, 8, 32)
        @test decide((16,), width) == base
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
    elt, n, k, operands = matrix_instruction(asm)
    @test elt == "OpTypeFloat 32" && n == 8
    @test occursin(r"^OpConstant %\S+ 16$", k)
    @test issetequal(operands, PACKED_F16)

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
    @test msg !== nothing && occursin("InvalidIRError", msg) && occursin(MATRIX_EXT, msg)
end

# every form for both emitters: one instruction, with M, the result type, K and operands
const SPIRV_TYPES = Dict(Float32 => "OpTypeFloat 32", Float16 => "OpTypeFloat 16",
                         Int16 => "OpTypeInt 16 0", Int32 => "OpTypeInt 32 0")
@testset "SPIR-V of $(nameof(f)) into $TC, M = $M ($backend)" for
        backend in (:llvm, :khronos), (f, TA, TC, RA, RB, RC, K, operands) in FORMS,
        M in (8, 4, 2, 1)
    with = synthetic_config(; backend, extensions = [MATRIX_EXT], sub_group_size = 16)
    asm = spirv_asm(forms_kernel, forms_args(f, RA, RB, RC, M, 1), with)
    elt, n, k, ops = matrix_instruction(asm)
    @test elt == SPIRV_TYPES[RC] && n == M
    @test occursin(Regex("^OpConstant %\\S+ $K\$"), k)
    @test issetequal(ops, operands)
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

# Every form, one tile and step, then 3 tiles of 2 steps, with a nonzero C, on integers that
# are exact in every type: small ones for floating-point inputs, and any for 8-bit ones.
bf16(x) = UInt16(reinterpret(UInt32, Float32(x)) >> 16) % Int16
from_bf16(x) = reinterpret(Float32, UInt32(reinterpret(UInt16, x)) << 16)
encode(T, x) = T === :bf16 ? bf16(x) : T(x)
# lane l holds A[r, K÷16 * (l-1) .+ (1:K÷16)] in element r, and B[:, l] in its 8 registers
pack_a(RA, x) = permutedims(reinterpret(RA, permutedims(x)))
pack_b(RB, x) = reinterpret(RB, x)
if (8, 16, 16) in shapes
    @testset "execution of $(nameof(f)) into $TC, M = $M, $tiles × $steps" for
            (f, TA, TC, RA, RB, RC, K) in FORMS, M in (8, 4, 2, 1),
            (tiles, steps) in ((1, 1), (3, 2))
        range = TA in (Int8, UInt8) ? (Int(typemin(TA)):Int(typemax(TA))) : (-2:2)
        A = [rand(range, M, K) for s in 1:steps, t in 1:tiles]
        B = [rand(range, K, 16) for s in 1:steps, t in 1:tiles]
        C = rand([-8:-1; 1:8], M, 16, tiles)
        a = reshape(stack(pack_a(RA, encode.(TA, x)) for x in A), M, 16, steps, tiles)
        b = reshape(stack(pack_b(RB, encode.(TA, x)) for x in B), 8, 16, steps, tiles)
        d = oneArray{RC}(undef, M, 16, tiles)
        @oneapi items=16*tiles sub_group_size=16 forms_kernel(
            f, d, oneArray(a), oneArray(b), oneArray(encode.(TC, C)), Val(M), Val(steps))
        D = TC === :bf16 ? from_bf16.(Array(d)) : Array(d)
        @test D == C .+ stack(sum(A[s, t] * B[s, t] for s in 1:steps) for t in 1:tiles)
    end
end
