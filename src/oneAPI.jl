module oneAPI

using GPUArrays
using Adapt

using GPUCompiler
import GPUToolbox

using SpecialFunctions

import Preferences

import KernelInterface

using LLVM, LLVM.IR, LLVM.Build, LLVM.Interop
using Core: LLVMPtr

import IntelITT

# Load both SPIR-V codegen back-ends: GPUCompiler resolves the tool from the target's
# `backend` field (`:khronos` -> translator, `:llvm` -> LLVM back-end) via a LazyModule that
# looks the JLL up in `Base.loaded_modules`, so both must be loaded for either path to work.
# The LTS stack uses the translator; the rolling stack (ONEAPI_LTS=0) uses the LLVM back-end.
using SPIRV_LLVM_Translator_jll, SPIRV_LLVM_Backend_jll, SPIRV_Tools_jll
using oneAPI_Support_jll

export oneL0

# core library
include("../lib/utils/APIUtils.jl")
include("../lib/level-zero/oneL0.jl")
using .oneL0
functional() = oneL0.functional[]

# the size of an array element. this differs from `sizeof` for isbits unions whose size isn't
# a multiple of their alignment, e.g., `Union{Int64,NTuple{3,Int32}}` (12 vs. 16 bytes).
# Generated so it stays a constant in device code, also under `--check-bounds=no`
@generated aligned_sizeof(::Type{T}) where {T} = :($(Base.aligned_sizeof(T)))

# device functionality
import SPIRVIntrinsics
SPIRVIntrinsics.@import_all
SPIRVIntrinsics.@reexport_public
Base.Experimental.@MethodTable(method_table)
include("device/runtime.jl")
include("device/array.jl")
include("device/quirks.jl")
include("device/atomics.jl")
include("device/matrix.jl")

# essential stuff
include("context.jl")

# array abstraction
include("memory.jl")
include("pool.jl")
include("array.jl")

# compiler implementation
include("compiler/compilation.jl")
include("compiler/arguments.jl")
include("compiler/execution.jl")
include("compiler/prebuilt.jl")
include("compiler/exceptions.jl")
include("compiler/reflection.jl")

# oneAPI_Support_jll only provides Linux and Windows binaries
if Sys.islinux() || Sys.iswindows()
# library interop
include("../lib/support/Support.jl")
include("../lib/sycl/SYCL.jl")
using .SYCL
export SYCL

# array libraries
include("../lib/mkl/oneMKL.jl")
export oneMKL
end

# integrations and specialized functionality
include("broadcast.jl")
include("random.jl")
include("utils.jl")

# profiling
include("../lib/pti/PTI.jl")
include("profiling.jl")
include("profile.jl")

include("oneAPIKernels.jl")
import .oneAPIKernels: oneAPIBackend
export oneAPIBackend

# whether precompilation workloads can use the GPU, also those of downstream packages like
# AcceleratedKernels' oneAPI extension. precompilation processes don't initialize the
# driver when loading oneAPI, so this does, once and without reporting why the GPU can't
# be used. disabled with the `precompile` preference.
const precompile_probe = Ref{Union{Nothing,Bool}}(nothing)
const precompile_probe_lock = ReentrantLock()
function can_precompile()
    ccall(:jl_generating_output, Cint, ()) == 1 || return false
    Preferences.@load_preference("precompile", true) || return false
    @lock precompile_probe_lock begin
        if precompile_probe[] === nothing
            precompile_probe[] = probe_runtime()
        end
        return precompile_probe[]::Bool
    end
end

# whether the runtime can be used: the SPIR-V tool for the selected codegen path (see
# `_compiler_config`), and a device supporting the in-order immediate command lists that
# streams require (see `create_stream`)
function probe_runtime()
    oneL0.initialize(; quiet=true)
    functional() || return false
    tool = oneL0.LTS[] ? SPIRV_LLVM_Translator_jll : SPIRV_LLVM_Backend_jll
    tool.is_available() || return false
    drv = first(drivers())
    devs = devices(drv)
    isempty(devs) && return false
    try
        oneL0.ZeImmediateCommandList(ZeContext(drv), first(devs);
                                     flags = oneL0.ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
                                     mode = oneL0.ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS)
    catch err
        err isa oneL0.ZeError || rethrow()
        return false
    end
    return true
end

# precompilation workloads (warming up the SPIR-V compilation pipeline, and the runtime)
include("compiler/precompile.jl")

# Work around a deadlock in Pkg's parallel precompilation on Julia 1.10, where it does
# not pass `loadable_exts` to `Base.compilecache` (the kwarg is accidentally commented
# out in Pkg's precompilation.jl), so a worker precompiling an extension freely loads
# other extensions. If such an extension is being precompiled concurrently by another
# worker, loading it blocks on a pidfile lock held by the Pkg driver, which in turn
# waits for our worker: a deadlock. This bites oneAPI in particular, as it triggers
# extensions of its own dependencies (AtomixoneAPIExt, AcceleratedKernelsoneAPIExt)
# that have identical trigger sets and are thus precompiled concurrently.
#
# Mimic what Pkg on 1.11+ does by disallowing extension loading when precompiling an
# extension. This needs to happen from `__init__`, which runs in the worker process
# right before loading of oneAPI completes and extension callbacks are processed.
function prevent_extension_deadlock()
    isdefined(Base, :loadable_extensions) || return
    isdefined(Base, :precompilation_target) || return
    Base.loadable_extensions === nothing || return  # Pkg already restricted loading
    target = Base.precompilation_target
    (target === nothing || target.uuid === nothing) && return

    # determine whether the precompilation target is an extension, i.e., whether its
    # entry-point lives in the `ext` directory of a parent package whose UUID also
    # generates the extension's UUID (the scheme used by `Base.insert_extension_triggers`)
    path = Base.locate_package(target)
    path === nothing && return
    dir = dirname(path)
    if basename(dir) != "ext"
        dir = dirname(dir)
        basename(dir) == "ext" || return
    end
    parent_uuid = nothing
    for proj in Base.project_names
        project_file = joinpath(dirname(dir), proj)
        if isfile(project_file)
            d = Base.parsed_toml(project_file)
            parent_uuid = get(d, "uuid", nothing)
            break
        end
    end
    parent_uuid isa String || return
    target.uuid == Base.uuid5(Base.UUID(parent_uuid), target.name) || return

    Base.loadable_extensions = Base.PkgId[]
    return
end

# The oldest Windows driver oneAPI.jl is tested with is Intel's 32.0.101.9261, which Level
# Zero reports as version 1.3.40674. Older drivers ship an IGC that, among other bugs, can't
# link SPIR-V's OpIAddCarry and OpISubBorrow, failing the compilation of e.g. reductions
# (32.0.101.6881, or 1.3.33511, is affected).
const MIN_WINDOWS_DRIVER_BUILD = 40674
windows_driver_outdated(version::VersionNumber) = version.patch < MIN_WINDOWS_DRIVER_BUILD

# advisory, so a driver that fails to answer must not keep oneAPI.jl from loading
function warn_if_windows_driver_outdated()
    drvs = try
        drivers()
    catch err
        err isa oneL0.ZeError || rethrow()
        @debug "Could not list the Level Zero drivers to check their version" exception=err
        return
    end
    for drv in drvs
        version = try
            oneL0.properties(drv).driverVersion
        catch err
            err isa oneL0.ZeError || rethrow()
            @debug "Could not query the version of a Level Zero driver" exception=err
            continue
        end
        if windows_driver_outdated(version)
            @warn """An Intel graphics driver reports Level Zero build $(version.patch), older than that of the oldest driver oneAPI.jl is tested with (32.0.101.9261, build $MIN_WINDOWS_DRIVER_BUILD). Kernels may fail to compile.
                     Please update the driver: https://www.intel.com/content/www/us/en/download/785597/intel-arc-graphics-windows.html"""
            return
        end
    end
end

function __init__()
    precompiling = ccall(:jl_generating_output, Cint, ()) != 0
    if precompiling
        @static if VERSION < v"1.11"
            prevent_extension_deadlock()
        end
        return
    end

    if oneL0.functional[]
        # slabs and device handles are process-local
        empty!(pools)
        empty!(eltype_support_cache)
        Base.@atomic oneAPIKernels.device_limits_cache.limits = oneAPIKernels.DeviceLimitsDict()
        POOL[] = oneL0.parse_env_bool("ONEAPI_MEMORY_POOL", true)
        BATCHING[] = oneL0.parse_env_bool("ONEAPI_COMMAND_BATCHING", true)

        # on Windows, NEO is part of the Intel graphics driver rather than NEO_jll
        @static if !Sys.iswindows()
            if oneL0.NEO_jll.is_available()
                # ensure that the OpenCL loader finds the ICD files from our artifacts
                ENV["OCL_ICD_FILENAMES"] = oneL0.NEO_jll.libigdrcl

                # oneL0's initialization loads NEO itself. Don't extend LD_LIBRARY_PATH for
                # child processes either: with a system NEO in e.g. /usr/lib, that directory
                # would override every JLL's RUNPATH in precompile workers and `Pkg.test`
                # (#778). A child that needs NEO loads oneAPI.jl, which loads NEO itself.
            end
        end

        # XXX: work around an issue with SYCL/Level Zero interoperability
        #      (see JuliaGPU/oneAPI.jl#417)
        ENV["SYCL_PI_LEVEL_ZERO_BATCH_SIZE"] = "1"

        Sys.iswindows() && warn_if_windows_driver_outdated()

        # last, so that the compiler runs with everything loaded so far
        GPUCompiler.freeze!(initialization_world)
    end
    return nothing
end

function set_debug!(debug::Bool)
    # the debug builds are those of NEO_jll and libigc_jll, which Windows doesn't use
    @static if Sys.iswindows()
        error("oneAPI debug mode is not available on Windows, where the driver and graphics compiler come with the Intel graphics driver")
    end
    for jll in [oneL0.NEO_jll, oneL0.NEO_jll.libigc_jll]
        Preferences.set_preferences!(jll, "debug" => string(debug); force=true)
    end
    @info "oneAPI debug mode $(debug ? "enabled" : "disabled"); please re-start Julia."
end

end
