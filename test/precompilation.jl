using oneAPI: GPUCompiler, LLVM

# Kernels compiled by a package's precompile workload are stored in its image, so a fresh
# session launches them without invoking the compiler. A user package precompiles a plain
# kernel and a relocation-carrying one (see relocations.jl); a separate process then launches
# both and counts compilations.
if GPUCompiler.supports_relocatable_ir() && LLVM.version() >= v"17"
    job = GPUCompiler.CompilerJob(
        GPUCompiler.methodinstance(typeof(identity), Tuple{Nothing}),
        oneAPI.compiler_config(oneAPI.device()))
    @test GPUCompiler.can_persist_results(job)

    mktempdir() do load_path
        # a precompiling process only initializes the driver when asked (`can_precompile`)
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
        jl = Base.julia_cmd()
        # a coverage-enabled session refuses the precompiled code of the packages it tracks
        filter!(arg -> !startswith(arg, "--code-coverage"), jl.exec)

        # process A: precompile the workload package
        run(setenv(`$jl -e 'using oneAPIPersistWorkload'`, env))

        # process B: a fresh session launches both kernels, which must also be correct, with
        # the relocation table resolved in this session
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
    end
end
