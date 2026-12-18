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
        checked_kernel(a, i) = (a[i] = 1f0; return)
        @compile_workload begin
            if oneAPI.can_precompile()
                touch(joinpath(@__DIR__, "precompiled"))
                out = oneArray([0f0])
                @oneapi reloc_kernel(out, false, Int32(0))
                @oneapi plain_kernel(out)
                @oneapi checked_kernel(out, 1)
                synchronize()
            end
        end
        end
        """)

        env = copy(ENV)
        pathsep = Sys.iswindows() ? ';' : ':'
        # the workload goes last: preferences are only read from the first entry
        env["JULIA_LOAD_PATH"] = join([Base.load_path()..., load_path], pathsep)
        # keep the cache files out of the user's depot
        env["JULIA_DEPOT_PATH"] = join([depot, DEPOT_PATH...], pathsep)
        jl = Base.julia_cmd()
        # coverage-enabled sessions reject precompiled code for tracked packages
        filter!(arg -> !startswith(arg, "--code-coverage"), jl.exec)

        # process A: precompile
        run(setenv(`$jl -e 'using oneAPIPersistWorkload'`, env))
        if !isfile(joinpath(load_path, "precompiled"))
            @test_skip "the precompiling process could not use the GPU"
            return
        end

        # process B: launch the kernels, resolving the relocation table in this session
        script = raw"""
        using oneAPIPersistWorkload, oneAPI
        using .oneAPIPersistWorkload: reloc_kernel, plain_kernel, checked_kernel
        c0 = oneAPI.compilations[]
        out = oneArray([-1f0])
        @oneapi reloc_kernel(out, false, Int32(0))
        @oneapi plain_kernel(out)
        ok = Array(out) == [2.5f0]
        # its throw sites come with it
        @oneapi checked_kernel(out, 2)
        exc = try synchronize(); nothing; catch err; err; end
        println("RESULT=", ok && exc isa oneAPI.KernelException &&
                           contains(exc.name, "BoundsError"))
        println("COMPILATIONS=", oneAPI.compilations[] - c0)
        """
        out = read(setenv(`$jl -e $script`, env), String)
        m = match(r"COMPILATIONS=(\d+)", out)
        compilations = m === nothing ? -1 : parse(Int, m.captures[1])
        @test contains(out, "RESULT=true")
        # Before 1.12.7, CodeInstances loaded from another process's package image never
        # revalidate, so their kernels are compiled again in every session (fixed by the
        # 1.13 serialization rework, backported to 1.12.7). On the 1.13 pre-releases they
        # only survive sometimes.
        if VERSION < v"1.13-"
            @test compilations == 0 broken=(VERSION < v"1.12.7")
        else
            @test compilations == 0 skip=(VERSION <= v"1.13.0-rc4")
        end
    end end
end
