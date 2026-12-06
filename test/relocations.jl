# the callee returns a box whose type tag is a Julia value, which the `isa` reads: the
# kernel reads it from its relocation table (and the callee is inlined to reach the table)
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

@testset "relocation table" begin
    out = oneArray([-1f0])
    k = @oneapi launch=false reloc_consume(out, false, Int32(0))
    if oneAPI.GPUCompiler.relocation_lowering(oneAPI.GPUCompiler.CompilerJob(
            oneAPI.GPUCompiler.methodinstance(typeof(reloc_free), Tuple{oneDeviceVector{Float32,1}}),
            oneAPI.compiler_config(oneAPI.device()))) === :table
        @test k.fun.reloc_table != 0
        @test (@oneapi launch=false reloc_free(out)).fun.reloc_table == 0
    end

    @oneapi reloc_consume(out, false, Int32(0))
    @test Array(out) == [1.5f0]
    @oneapi reloc_consume(out, true, Int32(7))
    @test Array(out) == [0f0]
end
