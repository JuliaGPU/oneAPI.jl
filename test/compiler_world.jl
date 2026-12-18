# The compiler runs in the world in which oneAPI.jl was initialized, both when launching
# kernels and when reflecting on them, so that both ignore compiler methods added later.

using oneAPI: GPUCompiler

# methods of the compiler added after oneAPI.jl was loaded: one that every compilation and
# reflection calls, and the entry point that the launch path calls itself. they are removed
# again at the end, as the worker process runs other tests after this one.
const late_calls = Ref(0)
function GPUCompiler.get_interpreter(@nospecialize(job::oneAPI.oneAPICompilerJob))
    late_calls[] += 1
    @invoke GPUCompiler.get_interpreter(job::GPUCompiler.CompilerJob)
end
function GPUCompiler.compile(f, target::Symbol, @nospecialize(job::oneAPI.oneAPICompilerJob))
    late_calls[] += 1
    @invoke GPUCompiler.compile(f, target::Symbol, job::GPUCompiler.CompilerJob)
end
const late_methods = [
    which(GPUCompiler.get_interpreter, Tuple{oneAPI.oneAPICompilerJob}),
    which(GPUCompiler.compile, Tuple{Any, Symbol, oneAPI.oneAPICompilerJob}),
]

function count_late(f)
    late_calls[] = 0
    f()
    late_calls[]
end

# an IO type defined after oneAPI.jl was loaded
struct LateIO <: IO
    buf::IOBuffer
end
Base.unsafe_write(io::LateIO, p::Ptr{UInt8}, n::UInt) = unsafe_write(io.buf, p, n)
Base.write(io::LateIO, x::UInt8) = write(io.buf, x)

function late_kernel(a)
    i = get_global_id()
    @inbounds a[i] = 2i
    return
end

try
@testset "compiler world" begin
    a = oneArray(zeros(Int, 4))
    tt = Tuple{oneDeviceArray{Int,1,oneAPI.AS.CrossWorkgroup}}

    @testset "the late methods are used outside of the compiler" begin
        source = GPUCompiler.methodinstance(typeof(late_kernel), tt)
        job = GPUCompiler.CompilerJob(source, oneAPI.compiler_config(device()))
        @test count_late(() -> GPUCompiler.get_interpreter(job)) == 1
        @test count_late(() -> GPUCompiler.compile((ir, meta) -> nothing, :llvm, job)) > 0
    end

    # each entry point compiles a kernel that no other one compiled yet
    entry_points = [
        "@oneapi" => f -> (@oneapi items=4 f(a); synchronize()),
        "code_typed" => f -> oneAPI.code_typed(f, tt),
        "code_warntype" => f -> oneAPI.code_warntype(devnull, f, tt),
        "code_llvm" => f -> oneAPI.code_llvm(devnull, f, tt; kernel=true),
        "code_spirv" => f -> oneAPI.code_spirv(devnull, f, tt; kernel=true),
        "@device_code_typed" => f -> (@device_code_typed @oneapi launch=false f(a)),
        "@device_code_warntype" => f -> (@device_code_warntype io=devnull @oneapi launch=false f(a)),
        "@device_code_llvm" => f -> (@device_code_llvm io=devnull @oneapi launch=false f(a)),
        "@device_code_spirv" => f -> (@device_code_spirv io=devnull @oneapi launch=false f(a)),
        "return_type" => f -> oneAPI.return_type(f, tt),
    ]
    @testset "$name" for (i, (name, entry)) in enumerate(entry_points)
        kernel = @eval function $(Symbol("late_kernel_$i"))(a)
            @inbounds a[get_global_id()] = $i
            return
        end
        @test count_late(() -> Base.invokelatest(entry, kernel)) == 0
    end

    @testset "printing to a late IO" begin
        for code in (oneAPI.code_warntype, oneAPI.code_llvm, oneAPI.code_spirv)
            io = LateIO(IOBuffer())
            code(io, late_kernel, tt; kernel=true)
            @test !isempty(take!(io.buf))
        end
        io = LateIO(IOBuffer())
        @device_code_llvm io=io @oneapi launch=false late_kernel(a)
        @test occursin("late_kernel", String(take!(io.buf)))
    end

    @testset "kernels defined after loading" begin
        @oneapi items=4 late_kernel(a)
        @test Array(a) == 2:2:8
    end
end
finally
    foreach(Base.delete_method, late_methods)
end
