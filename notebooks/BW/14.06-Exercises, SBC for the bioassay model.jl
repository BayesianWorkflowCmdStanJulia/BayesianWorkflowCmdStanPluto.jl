### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 792b359d-6adf-4688-8b6d-d53519f6103c
using Pkg

# ╔═╡ 38eaaf2f-619f-4590-9ab5-fe8c215b96d1
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 28888687-7b3f-4ccf-bfd3-17a01b3ab574
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ aa1df52a-4edf-4e06-ac45-fdc7bb2b8634
md" ## Chapter 14.4 - Simulation-based calibration checking: exercises 14.3 and 14.4."

# ╔═╡ 8d48d141-5c5a-4f2f-88a6-f15fb154b9f9
md" ##### Set page layout for notebook."

# ╔═╡ 10e95a6a-c0cb-463f-99c0-1d46e7ba04b1
notebook_layout()

# ╔═╡ fe4c8578-dd7b-4826-bb72-1057944b2468
md"""
SBC for the bioassay model of Section 3.5 with normal(0, ``\sigma_0``) priors for several ``\sigma_0`` (14.3) and with the design (number of groups, rats per group, doses) as input (14.4). The SBC function is the one of exercise 14.2.
"""

# ╔═╡ eae9764a-ebe3-426f-80b7-f7e11a917b2a
M = 99;

# ╔═╡ d052e027-5d61-4745-b37a-8e6223f70591
function sbc_table(sbc; by = :variable)
	combine(groupby(sbc, by), :rank => (r -> sbc_gamma(r, M)) => :gamma, :rank => length => :simulations,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
end;

# ╔═╡ db569b02-d050-49c7-ae80-0df90d7de63e
stan_bio = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
  real<lower=0> sigma0;
}
parameters {
  real a;
  real<lower=0> b;
}
model {
  a ~ normal(0, sigma0);
  b ~ normal(0, sigma0);
  y ~ binomial_logit(N, a + b * x);
}
";

# ╔═╡ dec5c06f-8499-4303-8a28-06945d3360c8
begin
	bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	m_bio = StanModel("bio_sbc_14", stan_bio)
	# the SBC function: priors normal(0, sigma0), b > 0, and the design (x, n) as inputs
	function sbc_bioassay(; sigma0 = 5.0, x = bioassay.dose, n = bioassay.batch_size, S = 500, seed = 20)
		gen(rng) = begin
			a, b = sigma0 * randn(rng), abs(sigma0 * randn(rng))
			((a = a, b = b), (J = length(x), x = x, N = n, y = rand.(rng, Binomial.(n, logistic.(a .+ b .* x))), sigma0 = sigma0))
		end
		sbc_run(m_bio, gen, S; vars = ["a", "b"], M, sampler = Sample(; num_samples = 250), ntasks = 5, seed)
	end
end;

# ╔═╡ cc082024-0df3-4b53-8abf-3e0a47ce53e9
md" ### Exercise 14.3: priors normal(0, ``\sigma_0``)."

# ╔═╡ fef11331-ca2d-4113-9174-dd792ee5e07c
begin
	sbc_s0 = reduce(vcat, [transform(sbc_bioassay(; sigma0 = s0, S = 300, seed = 30 + round(Int, s0)), [] => (() -> s0) => :sigma0) for s0 in [0.5, 2.0, 5.0, 25.0, 100.0]])
	sbc_table(sbc_s0; by = [:sigma0, :variable])
end

# ╔═╡ 271a3937-6529-4f7b-bec0-7f6b641fdea3
sbc_plot(transform(sbc_s0, [:sigma0, :variable] => ByRow((s, v) -> "σ₀ = $s: $v") => :variable); M, ncols = 4,
	title = "Bioassay model with normal(0, σ₀) priors")

# ╔═╡ 1d66f6ab-6514-4b3a-b4f6-40220a691787
md"
For large ``\sigma_0`` most simulated datasets are separated (all or none of the rats die in each group, with the switch between two doses), the posterior of ``b`` is mostly the prior's long tail, and the sampler has more trouble: 71% of the fits have divergences for ``\sigma_0 = 25`` and 95% for ``\sigma_0 = 100``, where the ranks of ``b`` fail the check. In this run ``a`` also fails for ``\sigma_0 = 5``, although the same prior passed in exercise 14.2 with other simulations; its ``\gamma`` is far below the threshold, so this is probably not chance alone. The divergences (12% of the fits) suggest that a fraction of the simulated posteriors are not fully explored, and whether 300 or 500 simulations catch that depends on which datasets are drawn. A small ``\sigma_0 = 0.5`` passes, but with 23% of fits with divergences: there the prior pulls ``b`` against its bound at zero.
"

# ╔═╡ 22325af5-7951-4bbf-8b5f-e6ac9be35dc0
md" ### Exercise 14.4: the design as input."

# ╔═╡ d690148e-f252-4829-86b8-5e5a07cddc61
md"
``J`` groups with log-doses evenly spaced over ``[-1, 1]``, ``n`` rats per group, priors normal(0, 5). ``\gamma`` (smallest over ``a`` and ``b``) and the fraction of fits with divergent transitions:
"

# ╔═╡ ddf72769-4ff1-498d-aa1a-e7f498634fad
begin
	designs = [(J = J, n = n) for J in [2, 4, 10] for n in [1, 5, 50]]
	sbc_design = reduce(vcat, map(designs) do d
		r = sbc_bioassay(; x = collect(range(-1, 1; length = d.J)), n = fill(d.n, d.J), S = 200, seed = 40 + 10d.J + d.n)
		transform(r, [] => (() -> d.J) => :J, [] => (() -> d.n) => :n)
	end)
	tab = combine(groupby(sbc_design, [:J, :n]), [:variable, :rank] => ((v, r) -> minimum(sbc_gamma(r[v .== w], M) for w in ["a", "b"])) => :min_gamma,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
	tab.calibrated = tab.min_gamma .> sbc_gamma_threshold(200, M; prob = 0.975)
	tab
end

# ╔═╡ d38ee41b-e4b6-4247-9905-e5443eaa4247
md"
The threshold here is for the smaller of two ``\gamma``'s (a 97.5% band for each, about 95% for the pair). Only ``J = 10`` groups with ``n = 1`` rat each fails: binary outcomes at ten doses often make the data separated, and the sampler explores the long tail of ``b`` badly. Larger ``n`` gives more divergences (up to 45% of the fits for ``J = 2``, ``n = 50``) but still passes with 200 simulations, a reminder that a passing check only rules out miscalibrations large enough to show up in that many simulations.
"

# ╔═╡ Cell order:
# ╠═792b359d-6adf-4688-8b6d-d53519f6103c
# ╠═38eaaf2f-619f-4590-9ab5-fe8c215b96d1
# ╠═28888687-7b3f-4ccf-bfd3-17a01b3ab574
# ╟─aa1df52a-4edf-4e06-ac45-fdc7bb2b8634
# ╟─8d48d141-5c5a-4f2f-88a6-f15fb154b9f9
# ╠═10e95a6a-c0cb-463f-99c0-1d46e7ba04b1
# ╟─fe4c8578-dd7b-4826-bb72-1057944b2468
# ╠═eae9764a-ebe3-426f-80b7-f7e11a917b2a
# ╠═d052e027-5d61-4745-b37a-8e6223f70591
# ╠═db569b02-d050-49c7-ae80-0df90d7de63e
# ╠═dec5c06f-8499-4303-8a28-06945d3360c8
# ╟─cc082024-0df3-4b53-8abf-3e0a47ce53e9
# ╠═fef11331-ca2d-4113-9174-dd792ee5e07c
# ╠═271a3937-6529-4f7b-bec0-7f6b641fdea3
# ╟─1d66f6ab-6514-4b3a-b4f6-40220a691787
# ╟─22325af5-7951-4bbf-8b5f-e6ac9be35dc0
# ╟─d690148e-f252-4829-86b8-5e5a07cddc61
# ╠═ddf72769-4ff1-498d-aa1a-e7f498634fad
# ╟─d38ee41b-e4b6-4247-9905-e5443eaa4247
