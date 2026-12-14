### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ d2b3b31d-47fa-4db6-ad67-3464965bc39b
using Pkg

# ╔═╡ 66febf3d-1b54-442c-acc3-33ba5c8c1aa8
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ a38d40ab-5727-4319-bdde-769b69c80ac1
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ ff5c0af3-5df5-4e0d-a0ee-c992ba5c54b5
md" ## Chapter 13.2 - Approximate algorithms: variational inference and Pathfinder."

# ╔═╡ 9bcfb79c-844c-475f-8acf-9624e8753791
md" ##### Set page layout for notebook."

# ╔═╡ 9b16cca9-ed99-4991-850f-9cdebd3963c7
notebook_layout()

# ╔═╡ 99a9d656-c604-4f69-a84d-d0dda1d40099
md"""
Section 13.2 of the book has no code; this notebook illustrates it with CmdStan's ADVI (mean-field and full-rank) and Pathfinder: their accuracy for the bioassay posterior, checked with the Pareto ``\hat{k}`` of the importance ratios; multi-path Pathfinder on a bimodal posterior; and Pathfinder draws as initial values for MCMC.
"""

# ╔═╡ 39266975-9e35-43d1-8a2d-c2050df0f518
begin
	bioassay = CSV.read(bw_datadir("bioassay", "bioassay.csv"), DataFrame)
	bioassay_data = (J = nrow(bioassay), x = bioassay.dose, N = bioassay.batch_size, y = bioassay.deaths)
end;

# ╔═╡ c6eb9bb9-b4c3-42cd-8ec1-158889b0dfbe
stan_bioassay = "
data {
  int<lower=0> J;
  vector[J] x;
  array[J] int<lower=0> N;
  array[J] int<lower=0> y;
}
parameters {
  real alpha;
  real beta;
}
model {
  alpha ~ normal(0, 5);
  beta ~ normal(0, 10);
  y ~ binomial_logit(N, alpha + beta * x);
}
";

# ╔═╡ 78fabd1d-8754-4857-969f-00001359d488
begin
	m_bio = StanModel("bioassay_13", stan_bioassay)
	nuts = posterior_df(stan(m_bio, Sample(; num_samples = 4000); data = bioassay_data, seed = 1))
	mf = DataFrame(stan(m_bio, Variational(; algorithm = :meanfield, output_samples = 4000); data = bioassay_data, seed = 1))
	fr = DataFrame(stan(m_bio, Variational(; algorithm = :fullrank, output_samples = 4000); data = bioassay_data, seed = 1))
	pf = DataFrame(stan(m_bio, Pathfinder(; num_paths = 4, psis_resample = false); data = bioassay_data, seed = 1))
	k_of(lr) = importance_weights(lr)[2]
	DataFrame(method = ["NUTS", "ADVI mean-field", "ADVI full-rank", "Pathfinder (4 paths, no resampling)"],
		mean_beta = [mean(nuts.beta), mean(mf.beta), mean(fr.beta), mean(pf.beta)],
		sd_beta = [std(nuts.beta), std(mf.beta), std(fr.beta), std(pf.beta)],
		cor_alpha_beta = [cor(nuts.alpha, nuts.beta), cor(mf.alpha, mf.beta), cor(fr.alpha, fr.beta), cor(pf.alpha, pf.beta)],
		pareto_k = [missing, k_of(mf.log_p__ .- mf.log_g__), k_of(fr.log_p__ .- fr.log_g__), k_of(pf.lp__ .- pf.lp_approx__)])
end

# ╔═╡ 8d4c7654-33fa-42ca-b3e8-26bf40ee3358
md"
Mean-field ADVI ignores the correlation of ``\alpha`` and ``\beta`` and underestimates the uncertainty; the full-rank version and Pathfinder capture the correlation, but no normal approximation has the long right tail of ``\beta``, and Pathfinder's draws are centered near the mode (its mean of ``\beta`` is too low). The Pareto ``\hat{k}`` of the importance ratios ``\log p - \log q`` tells how far off each approximation is (above 0.7 the importance weights cannot fix it).
"

# ╔═╡ 8397149a-b2a9-4f0f-9ec6-d4aa69ee0d7d
let
	f = Figure(; size = (1100, 330))
	for (j, (label, d)) in enumerate([("NUTS", nuts), ("ADVI mean-field", mf), ("ADVI full-rank", fr), ("Pathfinder", pf)])
		ax = Axis(f[1, j]; title = label, xlabel = "alpha", ylabel = j == 1 ? "beta" : "")
		scatter!(ax, d.alpha, d.beta; markersize = 2, color = (:steelblue, 0.4))
		xlims!(ax, -4, 8); ylims!(ax, -10, 40)
	end
	f
end

# ╔═╡ fee571c9-87ac-438e-8f00-b851008d5a74
md" ### Multi-path Pathfinder and multimodality."

# ╔═╡ e220c6a6-f8cd-4860-8ddd-a4778119e67d
md"
The bimodal ``t_4`` example of Section 12.3: data from a mixture of normals at ``\pm 5``, model ``y \sim t_4(\mu, 1)``. Each Pathfinder path starts at a different random initial value; the single-path approximations show which modes are found, and the importance weights estimate their relative mass:
"

# ╔═╡ 2ed896fb-62b0-4483-86c6-f22beef32060
stan_t4 = "
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 100);
  y ~ student_t(4, mu, 1);
}
";

# ╔═╡ cd6dfa1d-351f-4bd4-8a08-4fafb806a3be
begin
	rng_mm = Xoshiro(124)
	z_mm = rand(rng_mm, 100) .< 0.5
	y_mm = ifelse.(z_mm, -5, 5) .+ randn(rng_mm, 100)
	pf_mm = DataFrame(stan(StanModel("t4_13", stan_t4), Pathfinder(; num_paths = 8, psis_resample = false, init_alpha = 0.001);
		data = (N = 100, y = y_mm), seed = 5, init = 10.0))
	combine(groupby(pf_mm, :path__), :mu => mean => :mean_mu, :mu => std => :sd_mu)
end

# ╔═╡ 5e37a4ce-eac1-42a8-bb5a-8d8e69678878
let
	w, k = importance_weights(pf_mm.lp__ .- pf_mm.lp_approx__)
	(pareto_k = k, weight_mode_negative = sum(w[pf_mm.mu .< 0]), weight_mode_positive = sum(w[pf_mm.mu .> 0]))
end

# ╔═╡ 91757e20-3f3a-466b-9011-d951455efdef
md"
Initial values drawn from (-10, 10) send the paths to both modes. Within each mode the normal approximation is good, so the importance weights can estimate how the mass is shared between the modes, and here they put essentially all of it on the positive mode. That is right: 53 of the 100 points are in the positive cluster, and each point in the far cluster costs about 8.2 in log likelihood, so the negative mode is lower by a factor of about ``e^{-6 \cdot 8.2} \approx 10^{-21}``. MCMC chains stuck in the negative mode (as in Section 12.3) would get this badly wrong; Pathfinder's importance weights discard that mode.
"

# ╔═╡ bedca0b6-bd75-4a36-99a9-4437891b0682
md" ### Pathfinder for initial values."

# ╔═╡ 64e2473d-f393-47e0-87c3-79bb75044fa3
md"
The Poisson regression with large predictor values of Section 12.3, where default initial values left some chains stuck. Pathfinder draws as initial values for the four chains (CmdStan.jl takes a Pathfinder result as `init`):
"

# ╔═╡ b59b4ef9-93f5-4988-8603-1e4abf2ed465
stan_poisson_glm = "
data {
  int<lower=0> N;
  array[N] int<lower=0> y;
  matrix[N, 1] x;
}
parameters {
  real alpha;
  vector[1] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  y ~ poisson_log_glm(x, alpha, beta);
}
";

# ╔═╡ b3cda373-10f1-4bb3-a8ca-f40dc0083d08
begin
	m_pois = StanModel("poisson_glm_13", stan_poisson_glm)
	rng_p = Xoshiro(125)
	x_p = 3000 .* rand(rng_p, 100) .- 1000
	y_p = rand.(rng_p, Poisson.(exp.(1 .+ 0.0005 .* x_p)))
	pois_data = (N = 100, y = y_p, x = reshape(x_p, :, 1))
	fit_default = stan(m_pois, Sample(); data = pois_data, seed = 6, throw_on_error = false)
	pf_p = stan(m_pois, Pathfinder(); data = pois_data, seed = 6, init = 0.001)
	fit_pf = stan(m_pois, Sample(); data = pois_data, seed = 6, init = pf_p)
	DataFrame(map([("default initial values", fit_default), ("Pathfinder initial values", fit_pf)]) do (label, fit)
		x = draws_matrix(fit, "beta.1")
		(run = label, rhat = rhat(x), ess_bulk = ess_bulk(x), chain_means = round.(vec(mean(x; dims = 1)); sigdigits = 3))
	end)
end

# ╔═╡ Cell order:
# ╠═d2b3b31d-47fa-4db6-ad67-3464965bc39b
# ╠═66febf3d-1b54-442c-acc3-33ba5c8c1aa8
# ╠═a38d40ab-5727-4319-bdde-769b69c80ac1
# ╟─ff5c0af3-5df5-4e0d-a0ee-c992ba5c54b5
# ╟─9bcfb79c-844c-475f-8acf-9624e8753791
# ╠═9b16cca9-ed99-4991-850f-9cdebd3963c7
# ╟─99a9d656-c604-4f69-a84d-d0dda1d40099
# ╠═39266975-9e35-43d1-8a2d-c2050df0f518
# ╠═c6eb9bb9-b4c3-42cd-8ec1-158889b0dfbe
# ╠═78fabd1d-8754-4857-969f-00001359d488
# ╟─8d4c7654-33fa-42ca-b3e8-26bf40ee3358
# ╠═8397149a-b2a9-4f0f-9ec6-d4aa69ee0d7d
# ╟─fee571c9-87ac-438e-8f00-b851008d5a74
# ╟─e220c6a6-f8cd-4860-8ddd-a4778119e67d
# ╠═2ed896fb-62b0-4483-86c6-f22beef32060
# ╠═cd6dfa1d-351f-4bd4-8a08-4fafb806a3be
# ╠═5e37a4ce-eac1-42a8-bb5a-8d8e69678878
# ╟─91757e20-3f3a-466b-9011-d951455efdef
# ╟─bedca0b6-bd75-4a36-99a9-4437891b0682
# ╟─64e2473d-f393-47e0-87c3-79bb75044fa3
# ╠═b59b4ef9-93f5-4988-8603-1e4abf2ed465
# ╠═b3cda373-10f1-4bb3-a8ca-f40dc0083d08
