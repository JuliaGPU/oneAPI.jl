using Pkg

# Conda.jl fails to precompile when its root environment directory has been removed
# (e.g., by depot clean-up) while its deps.jl still points to it. Pre-create the
# directory so that precompilation succeeds; Conda lazily re-installs itself on use.
let deps_jl = joinpath(first(DEPOT_PATH), "conda", "deps.jl")
    if isfile(deps_jl)
        mod = Module()
        Base.include(mod, deps_jl)
        isdefined(mod, :ROOTENV) && mkpath(mod.ROOTENV)
    end
end

Pkg.activate(@__DIR__)
Pkg.instantiate()

using Git, TOML

# is this a full-fledged check-out? (in a worktree, .git is a file)
if ispath(joinpath(@__DIR__, "..", ".git"))
    # find out which version of oneAPI_Support_jll we are using
    Pkg.activate(joinpath(@__DIR__, ".."))
    Pkg.instantiate()
    deps = collect(values(Pkg.dependencies()))
    filter!(deps) do dep
        dep.name == "oneAPI_Support_jll"
    end
    jll = only(deps)
    @info "oneAPI_Support_jll version: $(jll.version)"

    # the JLL's README lists the oneAPI.jl revision it was built from
    readme_path = joinpath(jll.source, "README.md")
    readme = isfile(readme_path) ? read(readme_path, String) : ""
    m = match(r"https://github.com/JuliaGPU/oneAPI.jl \(revision: `([0-9a-f]{40})`\)", readme)
    source = m === nothing ? nothing : m[1]
    @info "oneAPI_Support_jll was built from oneAPI.jl revision $(something(source, "(unknown)"))"

    # compare the sources of the library with that revision
    repo = dirname(@__DIR__)
    inputs = ["deps/src", "deps/CMakeLists.txt", "deps/Project.toml"]
    if source !== nothing && !success(`$(git()) -C $repo cat-file -e "$(source)^{commit}"`)
        success(`$(git()) -C $repo fetch -q origin $source`)
    end
    up_to_date = source !== nothing &&
                 success(`$(git()) -C $repo cat-file -e "$(source)^{commit}"`) &&
                 success(`$(git()) -C $repo diff --quiet $source -- $inputs`)

    if up_to_date
        @info "The support library's sources have not changed since the JLL was built. Using the JLL's support library."
        # forget a library that an earlier local build in this checkout configured
        for dir in (repo, joinpath(repo, "test"))
            prefs = joinpath(dir, "LocalPreferences.toml")
            isfile(prefs) || continue
            toml = TOML.parsefile(prefs)
            if haskey(toml, "oneAPI_Support_jll")
                delete!(toml, "oneAPI_Support_jll")
                open(io -> TOML.print(io, toml), prefs, "w")
            end
        end
    else
        @info "The support library's sources have changed since the JLL was built. Building the support library locally."
        include(joinpath(@__DIR__, "build_local.jl"))
    end
else
    @warn """oneAPI.jl source code is not checked-out from Git.
             This means we cannot check for changes, and need to unconditionally build the support library."""
    include(joinpath(@__DIR__, "build_local.jl"))
end
