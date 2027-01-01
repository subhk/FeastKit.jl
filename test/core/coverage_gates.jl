using Test

@testset "Production verification gates" begin
    # CI must actually execute the opt-in suites, not merely mention them.
    # These tests catch workflow edits that would silently drop coverage.
    ci_workflow = read(joinpath(@__DIR__, "..", "..", ".github", "workflows", "ci.yml"), String)

    # Opt-in backend jobs still exist.
    @test occursin("FEASTKIT_TEST_DISTRIBUTED", ci_workflow)
    @test occursin("FEASTKIT_TEST_MPI", ci_workflow)
    @test occursin("MPI.mpiexec", ci_workflow)

    # The env-gated test suites are switched on. Checking for the
    # name alone would pass even when the variable is only named in a comment or
    # a skip message, which is how these suites stayed dormant.
    for flag in ("FEAST_RUN_LONG_TESTS", "FEAST_RUN_PARALLEL_TESTS", "FEASTKIT_TEST_PARALLEL")
        @test occursin(Regex("$(flag):\\s*'true'"), ci_workflow)
    end

    # Every env gate used by the suite must be enabled somewhere in the workflow,
    # so a newly added gate cannot default to "skipped forever".
    test_root = dirname(@__DIR__)
    runtests_source = join((read(joinpath(dir, file), String)
                           for (dir, _, files) in walkdir(test_root)
                           for file in files if endswith(file, ".jl")), "\n")
    gates = Set(m.captures[1] for m in eachmatch(r"get\(ENV,\s*\"([A-Z_]+)\"", runtests_source))
    for gate in gates
        @test occursin(gate, ci_workflow)
    end
end

@testset "Solver catch blocks let Ctrl-C through" begin
    # The drivers turn failures into info codes. Doing that to an
    # InterruptException would swallow a Ctrl-C, so every catch block has to let
    # one pass. The MPI drivers are exempt: all ranks must hear of a failure
    # before one of them may leave a solve.
    src = joinpath(@__DIR__, "..", "..", "src")
    files = [joinpath(src, "core", name) for name in ("feast_rci_drivers.jl", "feast_mixed_precision.jl")]
    for folder in ("kernel", "dense", "sparse", "banded", "matrixfree", "parallel")
        append!(files, filter(endswith(".jl"), readdir(joinpath(src, folder); join=true)))
    end
    for file in files
        lines = readlines(file)
        for i in findall(contains(r"^\s*catch\b"), lines)
            block = join(lines[i:min(i + 8, end)], '\n')
            @test occursin("rethrow(", block)
        end
    end
end
