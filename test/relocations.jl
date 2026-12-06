# the `isa` reads the boxed result's type tag from the relocation table
@noinline reloc_produce(cond::Bool, value::Int32) = cond ? value : 1.5f0
function reloc_consume(out, cond::Bool, value::Int32)
    x = reloc_produce(cond, value)
    @inbounds out[1] = x isa Float32 ? x : 0f0
    return
end

# relocations (and boxed constants under `:bake`) require inlining, which recursion prevents
@noinline reloc_recurse(n::Int32, cond::Bool, value::Int32) =
    n <= 0 ? (cond ? value : 1.5f0) : reloc_recurse(n - Int32(1), cond, value)
function reloc_consume_recursive(out, n::Int32, cond::Bool, value::Int32)
    x = reloc_recurse(n, cond, value)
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

    @test_broken begin
        @oneapi reloc_consume_recursive(out, Int32(3), false, Int32(0))
        Array(out) == [1.5f0]
    end
end
