# Sub-group matrix multiply-accumulate (SPV_INTEL_subgroup_matrix_multiply_accumulate)

const _MatrixVec{N, T} = NTuple{N, VecElement{T}}

# the numbers of rows M of A and C that the instruction supports, preferred first
const _MATRIX_ROWS = (8, 4, 2, 1)

# the `Matrix Multiply Accumulate Operands` of the instruction that the forms below use
const _MATRIX_A_SIGNED = 0x1
const _MATRIX_B_SIGNED = 0x2
const _MATRIX_C_BFLOAT16 = 0x4
const _MATRIX_RESULT_BFLOAT16 = 0x8
const _MATRIX_PACKED_INT8 = 0x10 | 0x20
const _MATRIX_PACKED_FLOAT16 = 0x400 | 0x800
const _MATRIX_PACKED_BFLOAT16 = 0x1000 | 0x2000

"""
    oneAPI.sub_group_f16_f16_matrix_mad_k16(a, b, c)

Compute `C + A * B` for an M×16 matrix `A`, a 16×16 matrix `B` and an M×16 matrix `C`, with
`Float16` inputs, as a single instruction of the sub-group. `M` is 8, 4, 2 or 1, and the
accumulator `C` and the result are `Float32` or `Float16`. Lane
`l = get_sub_group_local_id()` (from 1 to 16) passes column `l` of each matrix and gets
column `l` of the result:

- `a::NTuple{M, VecElement{Int16}}`: element `r` holds the bits of `A[r, l]`;
- `b::NTuple{8, VecElement{Int32}}`: element `i` holds the bits of `B[2i-1, l]` in its low
  and those of `B[2i, l]` in its high 16 bits;
- `c::NTuple{M, VecElement{T}}`, with `T` either `Float32` or `Float16`: element `r` holds
  `C[r, l]`;
- the result, of the same type as `c`, holds `(C + A * B)[r, l]` in element `r`.

For `M = 1`, `a`, `c` and the result are scalars (`Int16` and `T`) instead of tuples.

Only use this where [`oneAPI.subgroup_matrix_shapes`](@ref) reports the shape `(M, 16, 16)`
for `Float16` and the type of the accumulator, in a kernel launched with
`@oneapi sub_group_size=16`, and only in full sub-groups of 16 lanes, which all have to call
it together, i.e., with the same dynamic instance of the call. Kernels compiled for another
width, or for the compiler's choice of width, fail to compile when they use it, as long as
they are compiled with the default extensions; manual overrides of the compiler target's
extensions (e.g., `zefunction(...; extensions)`) aren't checked. The precision and order of
the operations are implementation-defined.

!!! warning
    This function is experimental, and may change or be removed in a minor release.
"""
function sub_group_f16_f16_matrix_mad_k16 end

"""
    oneAPI.sub_group_bf16_bf16_matrix_mad_k16(a, b, c)

Like [`oneAPI.sub_group_f16_f16_matrix_mad_k16`](@ref), but with `BFloat16` inputs, and a
`Float32` or `BFloat16` accumulator. The registers hold the bits of `BFloat16` values as
`Int16`: `a::NTuple{M, VecElement{Int16}}`, `b::NTuple{8, VecElement{Int32}}`, and, for a
`BFloat16` accumulator, `c::NTuple{M, VecElement{Int16}}` and the result. For `M = 1`, `a`,
`c` and the result are scalars.

Only use this where [`oneAPI.subgroup_matrix_shapes`](@ref) reports the shape `(M, 16, 16)`
for `BFloat16` and the type of the accumulator. That requires Julia's `Core.BFloat16`; the
function itself doesn't.

!!! warning
    This function is experimental, and may change or be removed in a minor release.
"""
function sub_group_bf16_bf16_matrix_mad_k16 end

"""
    oneAPI.sub_group_i8_i8_matrix_mad_k32(a, b, c)

Like [`oneAPI.sub_group_f16_f16_matrix_mad_k16`](@ref), but for an M×32 matrix `A` and a
32×16 matrix `B` of `Int8` values, and an `Int32` accumulator. Each register packs several
inputs, the first in the lowest bits:

- `a::NTuple{M, VecElement{Int16}}`: element `r` holds `A[r, 2l-1]` and `A[r, 2l]`;
- `b::NTuple{8, VecElement{Int32}}`: element `i` holds `B[4i-3, l]` to `B[4i, l]`;
- `c::NTuple{M, VecElement{Int32}}` and the result: element `r` holds row `r` of column `l`.

For `M = 1`, `a`, `c` and the result are scalars. Only use this where
[`oneAPI.subgroup_matrix_shapes`](@ref) reports the shape `(M, 16, 32)` for `Int8` and
`Int32`.

!!! warning
    This function is experimental, and may change or be removed in a minor release.
"""
function sub_group_i8_i8_matrix_mad_k32 end

"""
    oneAPI.sub_group_u8_u8_matrix_mad_k32(a, b, c)

Like [`oneAPI.sub_group_i8_i8_matrix_mad_k32`](@ref), but for `UInt8` inputs, which are
passed in unsigned registers: `a::NTuple{M, VecElement{UInt16}}` and
`b::NTuple{8, VecElement{UInt32}}`. The accumulator and the result are `Int32`.

Only use this where [`oneAPI.subgroup_matrix_shapes`](@ref) reports the shape `(M, 16, 32)`
for `UInt8` and `Int32`.

!!! warning
    This function is experimental, and may change or be removed in a minor release.
"""
function sub_group_u8_u8_matrix_mad_k32 end

# The forms of the instruction on Xe-HPC, with the names and register types of OpenCL's
# `intel_<name>` built-ins: the registers of A, B and C, K, and the operands.
const _MATRIX_FORMS = (
    (:sub_group_f16_f16_matrix_mad_k16, Int16, Int32, Float32, 16, _MATRIX_PACKED_FLOAT16),
    (:sub_group_f16_f16_matrix_mad_k16, Int16, Int32, Float16, 16, _MATRIX_PACKED_FLOAT16),
    (:sub_group_bf16_bf16_matrix_mad_k16, Int16, Int32, Float32, 16, _MATRIX_PACKED_BFLOAT16),
    (:sub_group_bf16_bf16_matrix_mad_k16, Int16, Int32, Int16, 16,
     _MATRIX_PACKED_BFLOAT16 | _MATRIX_C_BFLOAT16 | _MATRIX_RESULT_BFLOAT16),
    (:sub_group_i8_i8_matrix_mad_k32, Int16, Int32, Int32, 32,
     _MATRIX_PACKED_INT8 | _MATRIX_A_SIGNED | _MATRIX_B_SIGNED),
    (:sub_group_u8_u8_matrix_mad_k32, UInt16, UInt32, Int32, 32, _MATRIX_PACKED_INT8),
)
_matrix_register(T, n) = n == 1 ? T : _MatrixVec{n, T}
for (name, RA, RB, RC, K, operands) in _MATRIX_FORMS, M in _MATRIX_ROWS
    A, B, C = _matrix_register(RA, M), _matrix_register(RB, 8), _matrix_register(RC, M)
    # Both SPIR-V emitters lower calls to `__spirv_<instruction>` to that instruction, by
    # the Itanium mangling of the operands: K and the operand flags as `int` (constants, as
    # the instruction requires), and the vectors or scalars of A, B and C.
    # The result type gives M, and N is the sub-group width.
    @eval @device_function @inline $name(a::$A, b::$B, c::$C) =
        @builtin_ccall("__spirv_SubgroupMatrixMultiplyAccumulateINTEL", $C,
                       (Int32, $A, $B, $C, Int32), $(Int32(K)), a, b, c, $(Int32(operands)),
                       convergent = true)
end
