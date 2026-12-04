import EnzymeCore
import KernelInterface as KI
using oneAPI: GPUCompiler

@testset "compiler_job_from_backend" begin
    # compiled like `KI.kernel_function` compiles kernels for the back end
    for always_inline in (false, true)
        backend = oneAPIBackend(; always_inline)
        job = EnzymeCore.compiler_job_from_backend(backend, typeof(identity), Tuple{Float32})
        @test job isa GPUCompiler.CompilerJob
        @test job.config.always_inline == always_inline
        sub_group_size = KI.sub_group_size(backend)
        @test job.config.params.sub_group_size == (sub_group_size > 0 ? sub_group_size : nothing)
    end
end
