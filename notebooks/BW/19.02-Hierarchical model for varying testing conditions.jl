### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 3c2d0089-2047-49dd-8ded-3199111040b2
using Pkg

# ╔═╡ bd47670e-56af-4cbb-a69f-ad6afc1bb102
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 5322ff16-3e41-4eb3-a940-96d478c078f5
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 17fd5d75-2d92-4e54-9f0e-cffc94a22a57
md" ## Chapter 19.3 - Building up to a hierarchical model, coronavirus testing: hierarchical model for varying testing conditions."

# ╔═╡ e528d66a-7eef-412b-b3d4-2991bf03efa3
md" ##### Set page layout for notebook."

# ╔═╡ d23740aa-5d12-43fa-add2-d46d4e8d4448
notebook_layout()

# ╔═╡ b441b62a-228c-46a5-b49d-f37fcc07689d
md"""
Section 19.3 of the book: the 13 specificity and 3 sensitivity studies may have different specificities and sensitivities, so they get a hierarchical model on the logit scale (Figure 19.3), first with weak ``\text{normal}^+(0, 1)`` and then with stronger ``\text{normal}^+(0, 0.3)`` priors on the scales; and the power-scaling sensitivity of the weak-prior model (Figure 19.4).
"""

# ╔═╡ 299067e9-6d1d-4e38-82ef-8a400f705c70
# shortest posterior interval (Liu, Gelman and Zheng 2015), optionally including bounds of the parameter space
function spin(x; lower = nothing, upper = nothing, conf = 0.95)
	x = sort(vec(x))
	lower === nothing || (x = [lower; x])
	upper === nothing || (x = [x; upper])
	n = length(x)
	gap = round(Int, conf * n)
	width = x[(gap + 1):n] .- x[1:(n - gap)]
	i = argmin(width)
	(x[i], x[i + gap])
end;

# ╔═╡ 2ebb6c35-7ac2-4855-b5fe-d25710901b2b
# posterior densities when the prior (top row) or the likelihood (bottom row) is power scaled by α
function powerscale_dens(post, vars; alphas = (0.5, 1.0, 2.0), xlims = nothing)
	f = Figure(; size = (1000, 480))
	for (r, (comp, lr)) in enumerate([("Prior power-scaling", post.lprior), ("Likelihood power-scaling", post.log_lik)])
		Label(f[r, 0], comp; rotation = π / 2, tellheight = false)
		for (c, v) in enumerate(vars)
			ax = Axis(f[r, c]; title = r == 1 ? v : "")
			hideydecorations!(ax)
			for (α, color) in zip(alphas, (:blue, :black, :red))
				w, k = importance_weights((α - 1) .* lr)
				d = kde(post[:, v]; weights = Weights(w))
				lines!(ax, d.x, d.density; color, label = "α = $α" * (α == 1 ? "" : ", k = $(round(k; digits = 2))"))
			end
			xlims === nothing || xlims!(ax, xlims[c]...)
			r == 1 && c == 1 && axislegend(ax; position = :rt, labelsize = 10)
		end
	end
	f
end;

# ╔═╡ 10d66f4f-9680-4760-a536-c45a692dd0c3
md"
``\text{logit}(\gamma_j) \sim \text{normal}(\mu_\gamma, \sigma_\gamma)`` and ``\text{logit}(\delta_j) \sim \text{normal}(\mu_\delta, \sigma_\delta)``, where study 1 is the prevalence study itself (no calibration data, ``y = n = 0``), with ``\mu \sim \text{normal}(4, 2)`` and ``\sigma \sim \text{normal}^+(0, \tau)``.
"

# ╔═╡ 1505b608-1837-4800-8934-5a13685369cd
stan_santa_clara_hier = "
data {
  int y_sample;
  int n_sample;
  int J_spec;
  int J_sens;
  array[J_spec] int y_spec;
  array[J_spec] int n_spec;
  array[J_sens] int y_sens;
  array[J_sens] int n_sens;
  real logit_spec_prior_scale;
  real logit_sens_prior_scale;
}
parameters {
  real<lower=0, upper=1> p;
  real mu_logit_spec;
  real mu_logit_sens;
  real<lower=0> sigma_logit_spec;
  real<lower=0> sigma_logit_sens;
  vector<offset=mu_logit_spec, multiplier=sigma_logit_spec>[J_spec] logit_spec;
  vector<offset=mu_logit_sens, multiplier=sigma_logit_sens>[J_sens] logit_sens;
}
transformed parameters {
  vector[J_spec] spec = inv_logit(logit_spec);
  vector[J_sens] sens = inv_logit(logit_sens);
  real p_sample = p * sens[1] + (1 - p) * (1 - spec[1]);
}
model {
  y_sample ~ binomial(n_sample, p_sample);
  y_spec ~ binomial(n_spec, spec);
  y_sens ~ binomial(n_sens, sens);
  logit_spec ~ normal(mu_logit_spec, sigma_logit_spec);
  logit_sens ~ normal(mu_logit_sens, sigma_logit_sens);
  sigma_logit_spec ~ normal(0, logit_spec_prior_scale);
  sigma_logit_sens ~ normal(0, logit_sens_prior_scale);
  mu_logit_spec ~ normal(4, 2); // weak prior on mean of dist of specificity
  mu_logit_sens ~ normal(4, 2); // weak prior on mean of dist of sensitivity
}
generated quantities {
  real log_lik = binomial_lpmf(y_sample | n_sample, p_sample);
  real lprior = normal_lpdf(mu_logit_spec | 4, 2) +
                normal_lpdf(mu_logit_sens | 4, 2); 
}
";

# ╔═╡ c22aed51-4d26-438b-bd13-e6d5c54e4e50
begin
	m_hier = StanModel("santa_clara_hier", stan_santa_clara_hier)
	santaclara_data = (y_sample = 50, n_sample = 3330,
		J_spec = 14, y_spec = [0, 368, 30, 70, 1102, 300, 311, 500, 198, 99, 29, 146, 105, 50],
		n_spec = [0, 371, 30, 70, 1102, 300, 311, 500, 200, 99, 31, 150, 108, 52],
		J_sens = 4, y_sens = [0, 78, 27, 25], n_sens = [0, 85, 37, 35],
		logit_spec_prior_scale = 1.0, logit_sens_prior_scale = 1.0)
	sampler = Sample(; num_samples = 10_000, num_warmup = 10_000, delta = 0.99)
	res_3a = stan(m_hier, sampler; data = santaclara_data, seed = 1234)
	fit_3a = posterior_df(res_3a)
	(divergent = sum(sampler_diagnostics(res_3a).divergent), draws = nrow(fit_3a))
end

# ╔═╡ 1e3acec7-8156-4fe1-b423-736349e57ca0
md"
With the stronger priors, MCMC sometimes gets stuck in a minor mode, so the chains are initialized with Pathfinder, as in the book.
"

# ╔═╡ de7982c8-cc51-4365-88e1-4723d9b10373
begin
	data_3b = merge(santaclara_data, (logit_spec_prior_scale = 0.3, logit_sens_prior_scale = 0.3))
	pth_3b = stan(m_hier, Pathfinder(; num_paths = 10, max_lbfgs_iters = 100); data = data_3b, seed = 1234)
	res_3b = stan(m_hier, sampler; data = data_3b, seed = 1234, init = pth_3b)
	fit_3b = posterior_df(res_3b)
	(divergent = sum(sampler_diagnostics(res_3b).divergent), draws = nrow(fit_3b))
end

# ╔═╡ a39ff7ba-bb79-4c82-92c8-290986285e58
md" #### Figure 19.3: posterior median and shortest 95% interval, weak (left) and strong (right) priors on the scales."

# ╔═╡ 51b5d2f8-e31e-40ac-8180-ffd01c04c011
let
	bounds = Dict("p" => (0, 1), "spec.1" => (0, 1), "sens.1" => (0, 1))
	summ(post, v) = let (lo, hi) = haskey(bounds, v) ? spin(post[:, v]; lower = 0, upper = 1) : spin(post[:, v])
		"$(round(median(post[:, v]); digits = 3)) ($(round(lo; digits = 3)), $(round(hi; digits = 3)))"
	end
	vars = ["p", "spec.1", "sens.1", "mu_logit_spec", "mu_logit_sens", "sigma_logit_spec", "sigma_logit_sens"]
	DataFrame(parameter = ["Prevalence, π", "Specificity, γ₁", "Sensitivity, δ₁", "μ_γ", "μ_δ", "σ_γ", "σ_δ"],
		weak_prior_scale_1 = [summ(fit_3a, v) for v in vars], strong_prior_scale_0_3 = [summ(fit_3b, v) for v in vars])
end

# ╔═╡ acc718ea-2a5d-432e-b5cd-4945a4a7552a
md"
The book: prevalence 0.016 (0.000, 0.160) with the weak and 0.013 (0.001, 0.021) with the strong priors; sensitivity ``\delta_1`` 0.797 (0.065, 1.000) and 0.821 (0.622, 0.959); ``\mu_\delta`` 1.54; ``\sigma_\gamma`` 1.62 and 0.72; ``\sigma_\delta`` 0.87 and 0.39.

Here the upper end of the weak-prior interval is 9.5% instead of the book's 16%; the long right tail is poorly determined, and its endpoint varies between runs (there are also a few divergent transitions). Either way, with the weak prior a prevalence far above the 1.5% positive rate is possible: only three sensitivity studies inform ``\sigma_\delta``, so the sensitivity at the new site could be very low, and then a low positive rate is consistent with a high prevalence. We do not believe these tests have sensitivities below 50%. A ``\text{normal}^+(0, 0.3)`` prior on the scales means that the sensitivity of a new experiment is typically in ``\text{logit}^{-1}(1.54 \pm 0.3) = (0.78, 0.86)``, which seems reasonable, and gives a prevalence between 0.1% and 2.1%.

#### Figure 19.4: power-scaling sensitivity of the hierarchical model with the weak priors.

`lprior` contains the normal(4, 2) priors on ``\mu_\gamma`` and ``\mu_\delta``.
"

# ╔═╡ fdff11db-70b0-4895-a1ed-7036b959b151
powerscale_dens(fit_3a, ["p", "sens.1", "spec.1"]; xlims = [(0, 0.35), (0, 1), (0.98, 1)])

# ╔═╡ c846a8dc-90bd-414f-a30d-943f186da070
let
	shift(x, lr) = (sum(importance_weights(1.0 .* lr)[1] .* x) - sum(importance_weights(-0.5 .* lr)[1] .* x)) / std(x)
	DataFrame([(variable = v, prior = shift(fit_3a[:, v], fit_3a.lprior), likelihood = shift(fit_3a[:, v], fit_3a.log_lik),
		prior_k = importance_weights(1.0 .* fit_3a.lprior)[2]) for v in ["p", "sens.1", "spec.1"]])
end

# ╔═╡ 7a9cdbab-48ba-41fd-a0a4-405fccdf1a19
md"
(The table gives the change of the posterior mean between ``\alpha = 0.5`` and 2, in posterior sds.) The bulk of the prevalence posterior is not sensitive to power scaling of the prior, but its long tail is.
"

# ╔═╡ Cell order:
# ╠═3c2d0089-2047-49dd-8ded-3199111040b2
# ╠═bd47670e-56af-4cbb-a69f-ad6afc1bb102
# ╠═5322ff16-3e41-4eb3-a940-96d478c078f5
# ╟─17fd5d75-2d92-4e54-9f0e-cffc94a22a57
# ╟─e528d66a-7eef-412b-b3d4-2991bf03efa3
# ╠═d23740aa-5d12-43fa-add2-d46d4e8d4448
# ╟─b441b62a-228c-46a5-b49d-f37fcc07689d
# ╠═299067e9-6d1d-4e38-82ef-8a400f705c70
# ╠═2ebb6c35-7ac2-4855-b5fe-d25710901b2b
# ╟─10d66f4f-9680-4760-a536-c45a692dd0c3
# ╠═1505b608-1837-4800-8934-5a13685369cd
# ╠═c22aed51-4d26-438b-bd13-e6d5c54e4e50
# ╟─1e3acec7-8156-4fe1-b423-736349e57ca0
# ╠═de7982c8-cc51-4365-88e1-4723d9b10373
# ╟─a39ff7ba-bb79-4c82-92c8-290986285e58
# ╠═51b5d2f8-e31e-40ac-8180-ffd01c04c011
# ╟─acc718ea-2a5d-432e-b5cd-4945a4a7552a
# ╠═fdff11db-70b0-4895-a1ed-7036b959b151
# ╠═c846a8dc-90bd-414f-a30d-943f186da070
# ╟─7a9cdbab-48ba-41fd-a0a4-405fccdf1a19
