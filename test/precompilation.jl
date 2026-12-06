using oneAPI: GPUCompiler, LLVM

# kernels a package's workload compiled must launch in a fresh session without compiling
if GPUCompiler.supports_relocatable_ir() && LLVM.version() >= v"17"
    job = GPUCompiler.CompilerJob(
        GPUCompiler.methodinstance(typeof(identity), Tuple{Nothing}),
        oneAPI.compiler_config(oneAPI.device()))
    @test GPUCompiler.can_persist_results(job)

    mktempdir() do load_path; mktempdir() do depot
        # the marker records whether the precompiling process could use the GPU
        write(joinpath(load_path, "oneAPIPersistWorkload.jl"), """
        module oneAPIPersistWorkload
        using oneAPI, PrecompileTools
        @noinline produce(cond::Bool, value::Int32) = cond ? value : 1.5f0
        function reloc_kernel(out, cond::Bool, value::Int32)
            x = produce(cond, value)
            @inbounds out[1] = x isa Float32 ? x : 0f0
            return
        end
        plain_kernel(a) = (@inbounds a[1] += 1f0; return)
        @compile_workload begin
            if oneAPI.can_precompile()
                touch(joinpath(@__DIR__, "precompiled"))
                out = oneArray([0f0])
                @oneapi reloc_kernel(out, false, Int32(0))
                @oneapi plain_kernel(out)
                synchronize()
            end
        end
        end
        """)

        env = copy(ENV)
        env["JULIA_LOAD_PATH"] = join([Base.load_path()..., load_path], ':')
        # keep the cache files out of the user's depot
        env["JULIA_DEPOT_PATH"] = join([depot, DEPOT_PATH...], ':')
        jl = Base.julia_cmd()
        # coverage-enabled sessions reject precompiled code for tracked packages
        filter!(arg -> !startswith(arg, "--code-coverage"), jl.exec)

        # process A: precompile
        run(setenv(`$jl -e 'using oneAPIPersistWorkload'`, env))
        if !isfile(joinpath(load_path, "precompiled"))
            @test_skip "the precompiling process could not use the GPU"
            return
        end

        # process B: launch both, resolving the relocation table in this session
        script = raw"""
        using oneAPIPersistWorkload, oneAPI
        using .oneAPIPersistWorkload: reloc_kernel, plain_kernel
        c0 = oneAPI.compilations[]
        out = oneArray([-1f0])
        @oneapi reloc_kernel(out, false, Int32(0))
        @oneapi plain_kernel(out)
        println("RESULT=", Array(out) == [2.5f0])
        println("COMPILATIONS=", oneAPI.compilations[] - c0)
        """
        out = read(setenv(`$jl -e $script`, env), String)
        m = match(r"COMPILATIONS=(\d+)", out)
        @test contains(out, "RESULT=true")
        @test m !== nothing && parse(Int, m.captures[1]) == 0
    end end
end
