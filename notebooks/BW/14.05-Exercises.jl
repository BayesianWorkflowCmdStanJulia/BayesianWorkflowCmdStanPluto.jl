### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ cf2f67c9-224e-4618-9711-c1d9f23e3078
using Pkg

# ╔═╡ 56083dfc-6891-4839-953b-5cbb21c18b2b
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 045b4209-1c79-4ae1-921b-c18c98c6fe89
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ bfbe6914-96d0-4f2e-9d34-d9f2709d9ecc
md" ## Chapter 14.4 - Simulation-based calibration checking: exercises 14.1 and 14.2."

# ╔═╡ 7be25874-eb3c-4e97-8833-6e96840bcea3
md" ##### Set page layout for notebook."

# ╔═╡ 23566359-daf4-40f8-8b89-be07c3e6d495
notebook_layout()

# ╔═╡ 016faf7b-1371-46bb-bf74-9ea8fc269caf
md"""
SBC for the reciprocal regression of exercise 12.4 (14.1) and for the bioassay model of Section 3.5 (14.2). Exercises 14.3 and 14.4 and exercise 14.5 (the exam model of Section 4.4) are in the next two notebooks.
"""

# ╔═╡ 8735736f-2986-4f16-a181-ca97ad4d5b9d
M = 99;

# ╔═╡ 2066c13f-05cd-472c-bc22-1e9370527f98
# rank uniformity and sampler problems by variable, for one or more SBC runs
function sbc_table(sbc; by = :variable)
	combine(groupby(sbc, by), :rank => (r -> sbc_gamma(r, M)) => :gamma, :rank => length => :simulations,
		:divergent => (d -> mean(d .> 0)) => :fits_with_divergences, :max_rhat => (r -> mean(r .> 1.01)) => :fits_with_rhat_above_1_01)
end;

# ╔═╡ c02c691f-a1ec-4ec9-b394-e06660d06d81
md" ### Exercise 14.1: SBC for ``y_i \sim \text{normal}(1/(a + b x_i), \sigma)``."

# ╔═╡ 64cd0ff8-514b-41dc-9c23-72d4a65ec540
md"
The model of exercise 12.4 with ``a, b \sim \text{normal}^+(0, 1)`` and ``\sigma \sim \text{exponential}(1)``, and ``x_i \sim \text{uniform}(0, 10)`` drawn once and kept fixed.
"

# ╔═╡ 35bb8f47-9b68-458e-84dc-eeee7b0e8fb6
stan_recip = "
data {
  int<lower=0> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real<lower=0> a;
  real<lower=0> b;
  real<lower=0> sigma;
}
model {
  a ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma ~ exponential(1);
  y ~ normal(1 ./ (a + b * x), sigma);
}
";

# ╔═╡ 47e04c9e-cfa6-4bf6-aaa6-887ce071dd5e
begin
	m_recip = StanModel("recip_14", stan_recip)
	x_recip = 10 .* rand(Xoshiro(141), 100)
	function gen_recip(rng, N)
		a, b, σ = abs(randn(rng)), abs(randn(rng)), randexp(rng)
		x = x_recip[1:N]
		((a = a, b = b, sigma = σ), (N = N, x = x, y = 1 ./ (a .+ b .* x) .+ σ .* randn(rng, N)))
	end
	sbc_recip = reduce(vcat, [transform(sbc_run(m_recip, rng -> gen_recip(rng, N), 300; vars = ["a", "b", "sigma"], M,
			sampler = Sample(; num_samples = 250), ntasks = 5, seed = 10 + N), [] => (() -> N) => :N) for N in [100, 10, 1]])
	thr_300 = sbc_gamma_threshold(300, M)
	(gamma_threshold_95 = thr_300, table = sbc_table(sbc_recip; by = [:N, :variable]))
end

# ╔═╡ bdf223a5-dc63-4a32-975e-abd1bd3c9bc8
sbc_plot(transform(sbc_recip, [:N, :variable] => ByRow((n, v) -> "N = $n: $v") => :variable); M,
	title = "SBC for the reciprocal regression")

# ╔═╡ 4c3201ca-665f-4a9a-8285-8e47b0cedad1
md"
(a) With ``N = 100`` all three parameters pass the uniformity check (a ``\gamma`` above the threshold), ``a`` only just, and 9% of the fits have divergent transitions.

(b) With less data the sampler has more trouble: 54% of the fits have divergences for ``N = 10`` and 89% for ``N = 1``. For ``N = 10`` the ranks still pass. For ``N = 1`` the ranks of ``\sigma`` fail clearly. In theory SBC works for any amount of data (with ``N = 1`` the posterior is close to the prior, and calibration still holds), but only if the sampler explores the posterior; here it does not, the posterior of ``a`` and ``b`` given one observation has the funnel-like shapes of exercise 12.4, and SBC detects the result. (The fraction of fits with ``\hat{R}`` above 1.01 is high everywhere; with 250 draws per chain that threshold is strict, see exercise 11.5.)
"

# ╔═╡ 9d037e8d-91a7-4abd-8a88-5e52f7395290
md" ### Exercise 14.2: SBC for the bioassay model."

# ╔═╡ 2591315e-9de8-4d60-8eb0-88e0fb309f89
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

# ╔═╡ b897df60-2e54-4f1a-8ed3-0b725fd9a1e2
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
	sbc_bio5 = sbc_bioassay()
	(gamma_threshold_95 = sbc_gamma_threshold(500, M), table = sbc_table(sbc_bio5))
end

# ╔═╡ e2f8cce0-cbbc-4a16-ab83-833996885a60
sbc_plot(sbc_bio5; M, kind = :hist, ncols = 2, title = "Bioassay model, normal(0, 5) priors, the design of the data")

# ╔═╡ 493c0c58-bc13-4ac9-8ce9-b76781f77e89
md"
(a) The ranks pass the uniformity check for both parameters, though 13% of the fits have some divergent transitions (posteriors of ``b`` piled up against its lower bound or stretched out by separated data).

(b) With flat priors there is nothing to draw the parameters from: SBC needs a proper prior to generate the true values, and the posterior must be the update of that same prior. (With flat priors the posterior is also improper for some of the simulated datasets: all deaths or no deaths in every group.)
"

# ╔═╡ Cell order:
# ╠═cf2f67c9-224e-4618-9711-c1d9f23e3078
# ╠═56083dfc-6891-4839-953b-5cbb21c18b2b
# ╠═045b4209-1c79-4ae1-921b-c18c98c6fe89
# ╟─bfbe6914-96d0-4f2e-9d34-d9f2709d9ecc
# ╟─7be25874-eb3c-4e97-8833-6e96840bcea3
# ╠═23566359-daf4-40f8-8b89-be07c3e6d495
# ╟─016faf7b-1371-46bb-bf74-9ea8fc269caf
# ╠═8735736f-2986-4f16-a181-ca97ad4d5b9d
# ╠═2066c13f-05cd-472c-bc22-1e9370527f98
# ╟─c02c691f-a1ec-4ec9-b394-e06660d06d81
# ╟─64cd0ff8-514b-41dc-9c23-72d4a65ec540
# ╠═35bb8f47-9b68-458e-84dc-eeee7b0e8fb6
# ╠═47e04c9e-cfa6-4bf6-aaa6-887ce071dd5e
# ╠═bdf223a5-dc63-4a32-975e-abd1bd3c9bc8
# ╟─4c3201ca-665f-4a9a-8285-8e47b0cedad1
# ╟─9d037e8d-91a7-4abd-8a88-5e52f7395290
# ╠═2591315e-9de8-4d60-8eb0-88e0fb309f89
# ╠═b897df60-2e54-4f1a-8ed3-0b725fd9a1e2
# ╠═e2f8cce0-cbbc-4a16-ab83-833996885a60
# ╟─493c0c58-bc13-4ac9-8ce9-b76781f77e89
