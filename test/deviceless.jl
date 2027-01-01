using Test, oneAPI
using oneAPI: GPUCompiler

@testset "device-less configuration" begin
    config = oneAPI._compiler_config(nothing; supports_fp64=false)
    @test !config.target.supports_fp64
    @test config.target.backend == :llvm
    @test oneAPI._compiler_config(nothing; supports_fp64=true).target.supports_fp64
    @test_throws ArgumentError oneAPI._compiler_config(nothing; register_file=:invalid)

    f() = nothing
    job = GPUCompiler.CompilerJob(GPUCompiler.methodinstance(typeof(f), Tuple{}), config)
    image = oneAPI.compile_to_obj(job).image
    @test reinterpret(UInt32, image)[1] == 0x07230203
    mktemp() do path, io
        write(io, image)
        close(io)
        @test success(`$(oneAPI.SPIRV_Tools_jll.spirv_val()) $path`)
    end
end
