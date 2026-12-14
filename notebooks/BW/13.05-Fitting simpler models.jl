### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ caaf06ed-2f47-4923-8676-976f8c31d2aa
using Pkg

# ╔═╡ 90211d8d-a79f-481c-af3f-c77cb05d9323
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 15bb3f38-b750-4955-a043-8a4867f6dda9
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ a85ab71c-97ea-4123-bb3e-44c132d7e835
md" ## Chapter 13.5 - Approximate algorithms: fitting simpler models for computational purposes."

# ╔═╡ 6ca271a0-fd34-4b30-bfed-d61e19f9b39e
md" ##### Set page layout for notebook."

# ╔═╡ c5eee683-d1ac-490e-9180-daf97fc51c25
notebook_layout()

# ╔═╡ 5a42c8d3-d46d-47ba-a153-68e046cb9edd
md"""
Section 13.5 of the book has no code; this notebook illustrates some of its simplifications with the hierarchical model for the Kilpisjärvi monthly temperatures of Section 12.3 (each year a group of three summer months): pinning the group-level scale to a fixed value, a strong prior as a soft constraint, and fitting a subset of the data.
"""

# ╔═╡ b04a175f-d942-4c25-8fdb-2b8903ca81e5
begin
	kilpis = CSV.read(bw_datadir("kilpisjarvi", "kilpisjarvi-summer-temp.csv"), DataFrame; delim = ';')
	months = ["temp.june", "temp.july", "temp.august"]
	hier_data(rows) = (N = 3length(rows), K = length(rows), x = repeat(1:length(rows); inner = 3),
		y = vec(permutedims(Matrix(kilpis[rows, months]))))
end;

# ╔═╡ 308d255c-9707-4754-9239-199f4f6ab5a7
stan_hier = "
data {
  int<lower=0> N;
  int<lower=0> K;
  array[N] int<lower=1, upper=K> x;
  vector[N] y;
  int<lower=0, upper=2> mode;       // 0: estimate sigma0, 1: sigma0 fixed, 2: strong prior
  real<lower=0> sigma0_value;
}
parameters {
  real mu0;
  array[mode == 1 ? 0 : 1] real<lower=0> sigma0_par;
  vector[K] mu;
  real<lower=0> sigma;
}
transformed parameters {
  real sigma0 = mode == 1 ? sigma0_value : sigma0_par[1];
}
model {
  mu0 ~ normal(10, 10);
  if (mode == 0) sigma0_par ~ normal(0, 10);
  if (mode == 2) sigma0_par ~ normal(sigma0_value, 0.05);
  mu ~ normal(mu0, sigma0);
  sigma ~ lognormal(0, 0.5);
  y ~ normal(mu[x], sigma);
}
";

# ╔═╡ 2e3fdd6b-8631-4be1-b6cd-9fc88e6fa9dd
begin
	m_hier = StanModel("hier_13", stan_hier)
	runs = [("full model", 1:nrow(kilpis), 0, 0.25), ("sigma0 fixed at 0.25", 1:nrow(kilpis), 1, 0.25),
		("sigma0 ~ normal(0.25, 0.05)", 1:nrow(kilpis), 2, 0.25), ("full model, every 3rd year", 1:3:nrow(kilpis), 0, 0.25)]
	DataFrame(map(runs) do (label, rows, mode, v)
		t = @elapsed fit = stan(m_hier, Sample(; delta = 0.95); data = merge(hier_data(rows), (mode = mode, sigma0_value = v)), seed = 9)
		mu0 = draws_matrix(fit, "mu0")
		mu1 = draws_matrix(fit, "mu.1")
		(model = label, seconds = t, mu0_mean = mean(mu0), mu0_sd = std(vec(mu0)), mu1_mean = mean(mu1), mu1_sd = std(vec(mu1)),
		 ess_bulk_mu1 = ess_bulk(mu1), divergent = sum(sampler_diagnostics(fit).divergent))
	end)
end

# ╔═╡ 552dd7c3-015f-4691-baff-7bb83f6173d7
md"
Pinning the group-level scale (to roughly its posterior median, 0.24) removes the funnel: the ESS of the group means doubles, and the inference for the overall mean is practically unchanged; the uncertainty of the group means is slightly understated, as the uncertainty about ``\sigma_0`` is ignored. The strong prior behaves similarly while still letting ``\sigma_0`` move a little. Fitting a third of the years is faster, but it also illustrates the book's warning that simplifications can backfire: with fewer groups ``\sigma_0`` is less well determined, the funnel is worse, and there are hundreds of divergent transitions.
"

# ╔═╡ Cell order:
# ╠═caaf06ed-2f47-4923-8676-976f8c31d2aa
# ╠═90211d8d-a79f-481c-af3f-c77cb05d9323
# ╠═15bb3f38-b750-4955-a043-8a4867f6dda9
# ╟─a85ab71c-97ea-4123-bb3e-44c132d7e835
# ╟─6ca271a0-fd34-4b30-bfed-d61e19f9b39e
# ╠═c5eee683-d1ac-490e-9180-daf97fc51c25
# ╟─5a42c8d3-d46d-47ba-a153-68e046cb9edd
# ╠═b04a175f-d942-4c25-8fdb-2b8903ca81e5
# ╠═308d255c-9707-4754-9239-199f4f6ab5a7
# ╠═2e3fdd6b-8631-4be1-b6cd-9fc88e6fa9dd
# ╟─552dd7c3-015f-4691-baff-7bb83f6173d7
