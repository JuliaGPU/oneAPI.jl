# the `isa` reads the boxed result's type tag from the relocation table
@noinline reloc_produce(cond::Bool, value::Int32) = cond ? value : 1.5f0
function reloc_consume(out, cond::Bool, value::Int32)
    x = reloc_produce(cond, value)
    @inbounds out[1] = x isa Float32 ? x : 0f0
    return
end

function reloc_free(out)
    @inbounds out[1] = 1f0
    return
end

# before LLVM 17, kernels use `:bake`, whose boxed union constants IGC fails to compile
if oneAPI.LLVM.version() >= v"17"
@testset "relocation table" begin
    out = oneArray([-1f0])
    # launches pass the table of kernels that need one
    @test (@oneapi launch=false reloc_consume(out, false, Int32(0))).fun.reloc_table != 0
    @test (@oneapi launch=false reloc_free(out)).fun.reloc_table == 0

    @oneapi reloc_consume(out, false, Int32(0))
    @test Array(out) == [1.5f0]
    @oneapi reloc_consume(out, true, Int32(7))
    @test Array(out) == [0f0]
end
end
