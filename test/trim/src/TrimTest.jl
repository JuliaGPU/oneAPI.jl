module TrimTest
using oneAPI, KernelAbstractions

function increment(a)
    a[oneAPI.get_global_id()] += 1f0
    nothing
end
@kernel function increment_ka(a)
    i = @index(Global)
    a[i] += 1f0
end
function add_values(a, values)
    for x in values
        a[1] += x
    end
    nothing
end

# Without a GPU this checks only that the compiled program starts.
function main(args)
    if !oneAPI.functional()
        println(Core.stdout, "no oneAPI device")
        return 0
    end
    a = oneArray(zeros(Float32, 32))
    @oneapi items=32 groups=1 increment(a)
    compiled = @oneapi launch=false increment(a)
    compiled(a; items=32, groups=1)
    kernel = increment_ka(get_backend(a))
    kernel(a; ndrange=length(a))
    a .+= 1f0
    @assert Array(a) == fill(4f0, 32)
    # Make the trimmed program execute the through-memory argument path too.
    @oneapi items=1 groups=1 add_values(a, ntuple(_ -> 1f0, Val(600)))
    @assert Array(a)[1] == 604f0
    println(Core.stdout, "prebuilt kernels passed")
    0
end
@main
end
