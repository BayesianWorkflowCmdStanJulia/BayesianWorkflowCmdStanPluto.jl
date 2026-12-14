### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 8c81792b-6a14-4022-ad91-a213ec3a2e3a
using Pkg

# ╔═╡ 8f676962-242d-4d10-99d8-ccecc1cf17f2
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ b0da48e5-7414-4b7e-a75b-77589f73e395
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 90aa85ee-524a-46eb-9749-8ad7bdb091d4
md" ## Chapter 15.4 - Statistical modeling as software development: making it essentially reproducible."

# ╔═╡ fceabe2b-6f77-4bbf-896f-2ca5fbda91b9
md" ##### Set page layout for notebook."

# ╔═╡ d1eea90c-72e5-4c50-8f4e-ad110539030c
notebook_layout()

# ╔═╡ 71fc7e9f-d33e-450b-b6f2-3ad6ee1389ec
md"""
Chapter 15 of the book has no code. Section 15.4 asks that an analysis be *essentially* reproducible: someone else, or you later, can rerun it and get the same results to the precision that matters, which is not the same as bit-for-bit identical output (and not the same as replication, which asks whether a finding holds up in new data). The recommendations: run scripts rather than commands typed at a prompt, make each script self-contained so it runs in a clean session or on another computer, and treat the scripts as documentation of what was run, even when running the project is a single line. For complex projects a series of scripts can be more practical than one large notebook, and for workflows that are repeated with small changes in data, priors or models, tools such as targets (R) and Snakemake recompute only the steps that changed. Bit-level reproduction requires every piece of hardware and software to be specified with its version, and becomes almost impossible as time passes, even with a Docker container; practical equivalence is the goal. If such a reproduction changes the conclusions (beyond non-significant digits), the original results were not robust.

This notebook looks at seeds, at why bit-level identity is the wrong target, at hidden state, and at recording the computing environment.
"""

# ╔═╡ 35d813d5-64b4-4095-b0df-5d18b8bf19dd
md" ### The same seed gives the same draws."

# ╔═╡ ffe2161a-3cd4-45d1-b81e-8abba8e0486f
stan_repro = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ exponential(1);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ bc9026c6-8cc7-4980-bec4-0a66011a14a9
begin
	m_repro = StanModel("reproducible_1504", stan_repro)
	data_repro = (N = 50, y = 3 .+ 2 .* randn(Xoshiro(1541), 50))
	post_a = posterior_df(stan(m_repro, Sample(); data = data_repro, seed = 1541))
	post_b = posterior_df(stan(m_repro, Sample(); data = data_repro, seed = 1541))
	post_a == post_b
end

# ╔═╡ 368c59e5-fa26-4b07-8cdd-3911052848fb
md"
On the same computer with the same software, CmdStan with the same seed repeats its draws exactly. That is useful for debugging, but it is a property of the setup, not of the analysis. With other seeds the draws differ, and the results should agree within Monte Carlo error:
"

# ╔═╡ 4bd3d25c-d080-47a0-ad30-cb16ffb00d3e
seed_runs = DataFrame(map([1541, 1, 2, 3, 4]) do seed
	fit = stan(m_repro, Sample(); data = data_repro, seed)
	mu = draws_matrix(fit, "mu")
	(seed = seed, mean_mu = mean(mu), mcse_mean_mu = mcse_mean(mu), q95_mu = quantile(vec(mu), 0.95))
end)

# ╔═╡ e0372367-4655-487e-a4cf-0cdfbab1671b
(spread_of_means = maximum(seed_runs.mean_mu) - minimum(seed_runs.mean_mu),
 typical_mcse = mean(seed_runs.mcse_mean_mu),
 posterior_sd = std(post_a.mu))

# ╔═╡ f4aa8231-81e3-479a-99eb-97781a1385f6
md"
The means differ by a few times the MCSE, which is a small fraction of the posterior sd. Reported to the number of digits the MCSE supports (Section 11.6), they are the same result. A conclusion that depended on the seed would be a sign that more draws, or a different model, are needed.
"

# ╔═╡ 3e676f92-3bae-41ee-aea3-cfc2adef28cf
md" ### Practically equivalent, not bit-identical."

# ╔═╡ 5cc22a4b-c8cf-4da3-b3b8-db7e05158f69
md"
Floating-point addition is not associative, so the same numbers added in a different order give slightly different sums. Parallel chains, multithreading, a different compiler, math library or processor all change the order of operations:
"

# ╔═╡ 05afc61b-0c43-4b56-b7ff-f8f604b9dc63
let x = randn(Xoshiro(1542), 10^6)
	s1, s2, s3 = sum(x), foldl(+, x), sum(reverse(x))
	(pairwise = s1, left_to_right = s2, reversed = s3,
	 identical = s1 == s2 == s3, approximately_equal = s1 ≈ s2 ≈ s3, largest_difference = maximum(abs.([s1 - s2, s1 - s3, s2 - s3])))
end

# ╔═╡ a267ccc8-b1ab-4764-addc-5a71446342c1
md"
Random number streams are not fixed either. Julia does not promise that a seeded generator gives the same numbers in a later Julia version, and R's generators differ from Julia's. That is why the simulated data in these notebooks differ from the book's, and why `docs/Todo.md` lists a deviation only when it changes what the text says. Practical equivalence of the results is the realistic target.
"

# ╔═╡ e4e324cd-3e9f-4385-9351-17e53548bb8a
md" ### No hidden state: self-contained scripts."

# ╔═╡ f45c2bd4-c624-4376-8dd4-034ac32c3e51
md"
Commands typed at the REPL leave no record and can depend on variables set long before. A script that runs from a clean start documents exactly what was done. As a test, two small scripts are written to a temporary folder and each is run twice in a fresh Julia process that does not load a startup file. The first is self-contained:
"

# ╔═╡ 0ef6d4e3-0e2e-4380-af3b-28a3efec0a91
script_ok = """
using Random, Statistics
rng = Xoshiro(2026)
y = 10 .+ 2 .* randn(rng, 100)
println("mean ", round(mean(y); digits = 4), ", sd ", round(std(y); digits = 4))
""";

# ╔═╡ 100555be-b98f-4020-b367-10fff49e0f2e
md"
The second uses a variable, `threshold`, that was set in an earlier interactive session and never written into the script:
"

# ╔═╡ f8ca2268-e860-45ec-b821-36ced013c8f7
script_hidden = """
using Random, Statistics
rng = Xoshiro(2026)
y = 10 .+ 2 .* randn(rng, 100)
println("share above threshold ", mean(y .> threshold))
""";

# ╔═╡ 9e799c80-fc27-4d08-99f9-2beadfade25b
"""
    run_fresh(source)

Write `source` to a file in a temporary folder and run it in a new Julia process
(no startup file, an empty project), returning whether it succeeded and its output.
"""
function run_fresh(source)
	dir = mktempdir()
	file = joinpath(dir, "script.jl")
	write(file, source)
	out, err = IOBuffer(), IOBuffer()
	cmd = `$(Base.julia_cmd()) --startup-file=no --project=$dir $file`
	ok = success(pipeline(ignorestatus(cmd); stdout = out, stderr = err))
	msg = ok ? String(take!(out)) : String(take!(err))
	(ok = ok, output = strip(first(split(msg, "\nStacktrace"))))
end;

# ╔═╡ 925fa1a7-1050-4de7-a71e-1bbfaf8e53a6
DataFrame(map([("self-contained", script_ok), ("hidden state", script_hidden)]) do (name, src)
	r1, r2 = run_fresh(src), run_fresh(src)
	(script = name, runs = r1.ok, same_output_twice = r1.output == r2.output, output = r1.output)
end)

# ╔═╡ 3844f90e-b7c6-4aad-873c-fa480656930a
md"
The self-contained script gives the same output in every clean session; the other one fails as soon as it is run outside the session it was written in, which is the best outcome: it would be worse if it silently picked up some other value of `threshold`.

Pluto notebooks get much of this for free. A cell can only use variables defined in the notebook, deleting a cell removes its variables, and the notebook is rerun top to bottom when it is opened, so there is no hidden state between sessions. Pluto also reruns only the cells that depend on a change, a small-scale version of what targets and Snakemake do for a whole pipeline. The first cells of each notebook activate the project environment explicitly. In line with the book's preference for a series of scripts over one long document, each section of the book gets its own notebook here, and shared code is in the support package (the book's own R scripts are in its repository, `avehtari/Bayesian-Workflow`).
"

# ╔═╡ bde8d870-7d24-4ee3-937c-b9f9ac08c34c
md" ### Recording the computing environment."

# ╔═╡ 70475db0-4190-41aa-a45f-0d9de049d1e9
md"
Each notebook activates the `BayesianWorkflowCmdStanPluto` project, whose `Manifest.toml` (in the repository) pins the version of every package; `Pkg.instantiate()` on another computer installs exactly those versions. The manifest also records the Julia version it was made with:
"

# ╔═╡ 59960203-134f-4798-ba59-bcaa53459d6e
let manifest = expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto/Manifest.toml")
	isfile(manifest) ? strip(only(filter(startswith("julia_version"), readlines(manifest)))) : "no Manifest.toml"
end

# ╔═╡ 7fd69df6-95e2-43d4-b18d-9eeb6a1fe8fc
md"
The packages the notebooks load directly, with their versions:
"

# ╔═╡ dcc2c805-c9e6-49c8-84c3-9fbb10888082
sort(DataFrame([(package = p.name, version = isnothing(p.version) ? "stdlib" : string(p.version))
	for p in values(Pkg.dependencies()) if p.is_direct_dep]), :package)

# ╔═╡ b7b5655b-3410-4f59-ae98-d263e0e3d490
md"
CmdStan is not a Julia package, so its version is not in the manifest. A short record of the rest of the environment, the kind of stamp to save next to results that go into a report:
"

# ╔═╡ c3970097-0f5e-4513-bb43-edd4cfa0b972
environment_record = (
	date = Libc.strftime("%Y-%m-%d %H:%M", time()),
	julia = string(VERSION),
	cmdstan = let mk = joinpath(cmdstan_home(), "makefile")
		lines = isfile(mk) ? filter(startswith("CMDSTAN_VERSION"), readlines(mk)) : String[]
		isempty(lines) ? basename(rstrip(cmdstan_home(), '/')) : strip(split(first(lines), "=")[end])
	end,
	os = string(Sys.KERNEL, " ", Sys.MACHINE),
	cpu = strip(Sys.cpu_info()[1].model),
	threads = Threads.nthreads(),
)

# ╔═╡ 2e384095-56a3-4d35-8785-0eb4fdb6a091
md"
Together with the commit of the notebook repository (see the provenance record in notebook 15.02), the seed, and the package manifest, this identifies how a result was computed. Whether a rerun on different hardware or with newer software gives *practically* the same result is then a question that can be checked, as above with the seeds.
"

# ╔═╡ Cell order:
# ╠═8c81792b-6a14-4022-ad91-a213ec3a2e3a
# ╠═8f676962-242d-4d10-99d8-ccecc1cf17f2
# ╠═b0da48e5-7414-4b7e-a75b-77589f73e395
# ╟─90aa85ee-524a-46eb-9749-8ad7bdb091d4
# ╟─fceabe2b-6f77-4bbf-896f-2ca5fbda91b9
# ╠═d1eea90c-72e5-4c50-8f4e-ad110539030c
# ╟─71fc7e9f-d33e-450b-b6f2-3ad6ee1389ec
# ╟─35d813d5-64b4-4095-b0df-5d18b8bf19dd
# ╠═ffe2161a-3cd4-45d1-b81e-8abba8e0486f
# ╠═bc9026c6-8cc7-4980-bec4-0a66011a14a9
# ╟─368c59e5-fa26-4b07-8cdd-3911052848fb
# ╠═4bd3d25c-d080-47a0-ad30-cb16ffb00d3e
# ╠═e0372367-4655-487e-a4cf-0cdfbab1671b
# ╟─f4aa8231-81e3-479a-99eb-97781a1385f6
# ╟─3e676f92-3bae-41ee-aea3-cfc2adef28cf
# ╟─5cc22a4b-c8cf-4da3-b3b8-db7e05158f69
# ╠═05afc61b-0c43-4b56-b7ff-f8f604b9dc63
# ╟─a267ccc8-b1ab-4764-addc-5a71446342c1
# ╟─e4e324cd-3e9f-4385-9351-17e53548bb8a
# ╟─f45c2bd4-c624-4376-8dd4-034ac32c3e51
# ╠═0ef6d4e3-0e2e-4380-af3b-28a3efec0a91
# ╟─100555be-b98f-4020-b367-10fff49e0f2e
# ╠═f8ca2268-e860-45ec-b821-36ced013c8f7
# ╠═9e799c80-fc27-4d08-99f9-2beadfade25b
# ╠═925fa1a7-1050-4de7-a71e-1bbfaf8e53a6
# ╟─3844f90e-b7c6-4aad-873c-fa480656930a
# ╟─bde8d870-7d24-4ee3-937c-b9f9ac08c34c
# ╟─70475db0-4190-41aa-a45f-0d9de049d1e9
# ╠═59960203-134f-4798-ba59-bcaa53459d6e
# ╟─7fd69df6-95e2-43d4-b18d-9eeb6a1fe8fc
# ╠═dcc2c805-c9e6-49c8-84c3-9fbb10888082
# ╟─b7b5655b-3410-4f59-ae98-d263e0e3d490
# ╠═c3970097-0f5e-4513-bb43-edd4cfa0b972
# ╟─2e384095-56a3-4d35-8785-0eb4fdb6a091
