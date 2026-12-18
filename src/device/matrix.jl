# Sub-group matrix multiply-accumulate (SPV_INTEL_subgroup_matrix_multiply_accumulate)

const _MatrixVec{N, T} = NTuple{N, VecElement{T}}

# the `Matrix Multiply Accumulate Operands` MatrixAPackedFloat16INTEL and
# MatrixBPackedFloat16INTEL
const _MATRIX_PACKED_FLOAT16 = Int32(0x400 | 0x800)

"""
    oneAPI.sub_group_f16_f16_matrix_mad_k16(a, b, c)

Compute `C + A * B` for an 8×16 matrix `A`, a 16×16 matrix `B` and an 8×16 matrix `C`, with
`Float16` inputs and `Float32` accumulation, as a single instruction of the sub-group. Lane
`l = get_sub_group_local_id()` (from 1 to 16) passes column `l` of each matrix and gets
column `l` of the result:

- `a::NTuple{8, VecElement{Int16}}`: element `r` holds the bits of `A[r, l]`;
- `b::NTuple{8, VecElement{Int32}}`: element `i` holds the bits of `B[2i-1, l]` in its low
  and those of `B[2i, l]` in its high 16 bits;
- `c::NTuple{8, VecElement{Float32}}`: element `r` holds `C[r, l]`;
- the result, of the same type as `c`, holds `(C + A * B)[r, l]` in element `r`.

Only use this where [`oneAPI.subgroup_matrix_shapes`](@ref) reports the shape `(8, 16, 16)`
for `Float16` and `Float32`, in a kernel launched with `@oneapi sub_group_size=16`, and
only in full sub-groups of 16 lanes, which all have to call it together, i.e., with the
same dynamic instance of the call. Kernels compiled for another width, or for the
compiler's choice of width, fail to compile when they use it, as long as they are compiled
with the default extensions; manual overrides of the compiler target's extensions (e.g.,
`zefunction(...; extensions)`) aren't checked. The precision and order of the operations
are implementation-defined.

!!! warning
    This function is experimental, and may change or be removed in a minor release.
"""
@device_function @inline sub_group_f16_f16_matrix_mad_k16(a::_MatrixVec{8, Int16},
                                                          b::_MatrixVec{8, Int32},
                                                          c::_MatrixVec{8, Float32}) =
    # Both SPIR-V emitters lower calls to `__spirv_<instruction>` to that instruction, by
    # the Itanium mangling of the operands: K and the operand flags as `int` (constants, as
    # the instruction requires), and `short8`, `int8` and `float8` vectors for A, B and C.
    # The result type gives M, and N is the sub-group width.
    SPIRVIntrinsics.convergent_builtin(
        Val(:_Z45__spirv_SubgroupMatrixMultiplyAccumulateINTELiDv8_sDv8_iDv8_fi),
        _MatrixVec{8, Float32}, Int32(16), a, b, c, _MATRIX_PACKED_FLOAT16)
