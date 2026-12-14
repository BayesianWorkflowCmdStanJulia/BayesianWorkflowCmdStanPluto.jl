### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ ebbf8926-09d4-4ed9-b612-6127166be59c
using Pkg

# ╔═╡ 4e285866-a3ea-420a-9720-f650c1ce5cf7
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 6765236b-4664-439f-8b9e-f7d566ae6905
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ dc457978-f3df-46c8-bfe6-e0e33e2933dd
md" ## Chapter 5.6 - Building statistical models: the prior distribution."

# ╔═╡ 7d6b1eb8-6614-4370-bb18-c8572e7031e3
md" ##### Set page layout for notebook."

# ╔═╡ 650b8403-c766-4d08-b3a3-b1c547e26d2a
notebook_layout()

# ╔═╡ 22f20e6e-205b-4550-be98-e885d0e331df
md"""
Section 5.6 of the book: flat priors on different scales, an informative prior for a noisy estimate, default priors from meta-analyses of z-scores (Figure 5.4, from `misc/chapter_05/section_05_06`), and the LKJ prior for correlation matrices. The data for Figure 5.4 are the 86 replication z-values of the Open Science Collaboration (CC0) and one primary-efficacy z-value from each of 178 phase 3 placebo-controlled trials in the Cochrane database (Schwab, 2020, CC BY 4.0), prepared as in the book's `z-scores.Rmd`.
"""

# ╔═╡ c3bd754e-c430-41e0-a9f7-96366c8e62e2
md" ### Noninformative priors depend on the parameterization."

# ╔═╡ 71db8894-1610-4337-9150-683bf4c1205f
md"
``y \sim \text{binomial}(n, \theta)`` with ``n = 100`` and a uniform prior on ``\theta`` gives the posterior beta(``y+1, n-y+1``). For ``y = 3``, the book gives mean 0.04, sd 0.02 and 90% interval (0.014, 0.075); for ``y = 0``, mean 0.01, sd 0.01 and interval (0.001, 0.029):
"

# ╔═╡ 55cc67e9-8a54-43df-a91f-caca384dcffa
[(y = y, mean = mean(Beta(y + 1, 101 - y)), sd = std(Beta(y + 1, 101 - y)),
	interval_90 = quantile.(Beta(y + 1, 101 - y), [0.05, 0.95])) for y in (3, 0)]

# ╔═╡ 000ec1d9-2bb6-4dd8-a0de-524a4ec5bd18
md"
Now a uniform prior on ``\phi = \text{logit}(\theta)`` instead, with the book's Stan program:
"

# ╔═╡ 146cca41-8abc-48c9-be11-a672f8d97aec
stan_logit_flat = "
data {
  int y, n;
}
parameters {
  real phi;
}
model {
  y ~ binomial_logit(n, phi);
}
generated quantities {
  real theta = inv_logit(phi);
}
";

# ╔═╡ 4f39e563-86d2-4c55-873c-1cd3c421d717
begin
	m_logit_flat = StanModel("logit_flat", stan_logit_flat)
	fit_y3 = stan(m_logit_flat, Sample(); data = (y = 3, n = 100), seed = 1)
	fit_summary(fit_y3, [:phi, :theta])
end

# ╔═╡ 1446f1ed-9109-45e1-bfc1-ca92e7e9ccc3
md"
For ``y = 3`` the book gives mean 0.03, sd 0.017 and 90% interval (0.008, 0.061) for ``\theta``: close to the beta(4, 98) result. With ``y = 0`` the posterior is improper: ``\phi`` drifts toward ``-\infty`` and the chains do not converge (Section 12.3 shows the diagnostics in detail):
"

# ╔═╡ 17127ba8-6c31-4da3-8f74-4cf734bedba1
fit_y0 = stan(m_logit_flat, Sample(); data = (y = 0, n = 100), seed = 1, throw_on_error = false);

# ╔═╡ 3961cadc-d245-4ac3-a100-3404ac2743c3
if success(fit_y0)
	(summary = fit_summary(fit_y0, [:phi])[:, [:name, :Mean, :StdDev, Symbol("5%"), Symbol("95%"), :R_hat, :ESS_bulk]],
	 diagnostics = sampler_diagnostics(fit_y0))
else
	Base.Text(last(filter(!isempty, readlines(fit_y0.log_files[1]))))
end

# ╔═╡ 2f211740-8518-4661-a37a-ebaf5934f9bf
md"
A proper but very broad prior, ``\phi \sim \text{normal}(0, 100)``, gives a proper posterior that is dominated by the prior. The book reports a 90% interval of (-193, -72) for ``\phi``, a ridiculous ``(10^{-85}, 10^{-32})`` for ``\theta``:
"

# ╔═╡ 243d825d-3f85-458e-b21c-88f1efb2ea3e
stan_logit_normal = "
data {
  int y, n;
  real<lower=0> prior_sd;
}
parameters {
  real phi;
}
model {
  phi ~ normal(0, prior_sd);
  y ~ binomial_logit(n, phi);
}
";

# ╔═╡ d962d847-2ef4-40ba-a024-ab2027160c6b
begin
	m_logit_normal = StanModel("logit_normal", stan_logit_normal)
	fit_y0_100 = stan(m_logit_normal, Sample(); data = (y = 0, n = 100, prior_sd = 100.0), seed = 1)
	phi_0 = posterior_df(fit_y0_100).phi
	(phi_interval_90 = quantile(phi_0, [0.05, 0.95]),
	 log10_theta_interval_90 = quantile(phi_0, [0.05, 0.95]) ./ log(10))
end

# ╔═╡ ccfc0ee2-c83d-43fb-ac32-a0f890e8bd35
md"
(For very negative ``\phi``, ``\log_{10} \theta \approx \phi / \log 10``.) The lower end agrees with the book, the upper end does not: here it is about -11, not -72. A direct numerical computation of the posterior, below, gives the same interval, with a median of about -71, so the book's upper value may be the median. With ``y = 0`` the likelihood ``(1 + e^\\phi)^{-100}`` is close to 1 for ``\\phi`` below about -5 and falls to 0 above, so the posterior is close to the negative half of the normal(0, 100) prior:
"

# ╔═╡ 91e806de-30a2-46da-93da-a5c1191a706e
let
	φ = range(-500, 5; length = 200_001)
	logpost = logpdf.(Normal(0, 100), φ) .- 100 .* log1p.(exp.(φ))
	w = exp.(logpost .- maximum(logpost))
	cdf = cumsum(w) ./ sum(w)
	(numerical_interval_90 = [φ[findfirst(>=(0.05), cdf)], φ[findfirst(>=(0.95), cdf)]], numerical_median = φ[findfirst(>=(0.5), cdf)])
end

# ╔═╡ 0b3465ea-cf60-4d39-b071-d1ba3fb88509
md" ### Including prior information."

# ╔═╡ 97c526be-53b3-450d-b4d1-699c70ba5b9b
md"
An early-childhood intervention was estimated to increase adult earnings by 42%, with a standard error of 20%. Combining this with a normal(0, 0.10) prior from the literature (precision weighting):
"

# ╔═╡ 8c650c29-4218-4d80-8018-c60519389351
let
	w_prior, w_data = 1 / 0.10^2, 1 / 0.20^2
	(posterior_mean = (w_prior * 0 + w_data * 0.42) / (w_prior + w_data), posterior_sd = sqrt(1 / (w_prior + w_data)))
end

# ╔═╡ a3ab213f-6595-4347-9c4f-a4377b834eee
md" ### Using meta-analysis to estimate a default prior: Figure 5.4."

# ╔═╡ a9e4dbd5-e61c-4ae6-9f8b-2fd6b1a4c4c9
begin
	osc = CSV.read(bw_datadir("z_scores", "osc_replications.csv"), DataFrame)
	cochrane = CSV.read(bw_datadir("z_scores", "cochrane_phase3.csv"), DataFrame)
	(osc = nrow(osc), cochrane = nrow(cochrane))
end

# ╔═╡ 53eb0e10-0106-4251-8a34-14c327811ce0
md"
The z-values are modeled as a mixture of two zero-mean normals; with ``z \sim \text{normal}(\text{SNR}, 1)``, the signal-to-noise ratio then has the same mixture weights and standard deviations ``\tau_i = \sqrt{s_i^2 - 1}`` (deconvolution). The book's code fits this by maximum likelihood (`flexmix`); here it is a Stan program with a weak lognormal prior on the scales. For the OSC data only absolute z-values are available; a zero-mean mixture has the same likelihood shape for ``|z|``.
"

# ╔═╡ 9a5e4d5e-f29d-49bb-8c77-1202c82b2c2f
stan_zmix = "
data {
  int<lower=0> N;
  vector[N] z;
}
parameters {
  real<lower=0, upper=1> p;
  positive_ordered[2] s;
}
model {
  s ~ lognormal(1, 1);
  for (n in 1:N)
    target += log_mix(p, normal_lpdf(z[n] | 0, s[1]), normal_lpdf(z[n] | 0, s[2]));
}
generated quantities {
  vector[2] tau = sqrt(fmax(square(s) - 1, 0));
}
";

# ╔═╡ b4618a7d-0ab2-4f31-a1ad-dc89b986969c
begin
	m_zmix = StanModel("zmix", stan_zmix)
	fit_osc = stan(m_zmix, Sample(); data = (N = nrow(osc), z = osc.abs_z), seed = 1)
	fit_cochrane = stan(m_zmix, Sample(); data = (N = nrow(cochrane), z = cochrane.z), seed = 1)
	vcat([insertcols!(fit_summary(f, [:p, :s, :tau])[:, [:name, :Mean, Symbol("50%"), Symbol("5%"), Symbol("95%"), :R_hat]], 1, :corpus => c)
		for (c, f) in ["OSC" => fit_osc, "Cochrane" => fit_cochrane]]...)
end

# ╔═╡ 9e12abfa-a642-419f-9d51-327bd71abc48
md"
The book gives, for the Cochrane trials, z-value standard deviations 1.8 and 3.7 with proportions 0.42 and 0.58, hence a signal-to-noise distribution 0.42 normal(0, 1.5) + 0.58 normal(0, 3.5); and for the OSC experiments 0.57 normal(0, 1.2) + 0.43 normal(0, 4.1). The posterior medians here are close for OSC (the supplementary code of van Zwet and Gelman uses 0.57 normal(0, 0.7) + 0.43 normal(0, 4.0)) and somewhat different for Cochrane. The Cochrane values depend on which outcome is drawn for each trial (here a seeded random choice, as `sample_n` in the book's code), and posterior medians are not maximum likelihood estimates.
"

# ╔═╡ a1c1f89c-19cd-4294-9249-f7b8da868209
function mixture_density(post, x; snr = false)
	p, s1, s2 = median(post.p), median(post[:, snr ? "tau.1" : "s.1"]), median(post[:, snr ? "tau.2" : "s.2"])
	p .* pdf.(Normal(0, s1), x) .+ (1 - p) .* pdf.(Normal(0, s2), x)
end;

# ╔═╡ 61368a74-165a-44b9-a8ac-e3eac49da694
let
	post_o, post_c = posterior_df(fit_osc), posterior_df(fit_cochrane)
	xs = range(-10, 10; length = 400)
	f = Figure(; size = (1200, 380))
	ax = Axis(f[1, 1]; title = "(a) z-values from OSC replications (n = $(nrow(osc)))")
	hist!(ax, [-osc.abs_z; osc.abs_z]; bins = range(-10, 10; length = 31), normalization = :pdf, color = (:grey, 0.4), strokewidth = 1, strokecolor = :grey)
	lines!(ax, xs, mixture_density(post_o, xs); color = :black)
	ax = Axis(f[1, 2]; title = "(b) z-values from phase 3 RCTs (n = $(nrow(cochrane)))")
	hist!(ax, clamp.(cochrane.z, -10, 10); bins = range(-10, 10; length = 31), normalization = :pdf, color = (:grey, 0.4), strokewidth = 1, strokecolor = :grey)
	lines!(ax, xs, mixture_density(post_c, xs); color = :black)
	ax = Axis(f[1, 3]; title = "(c) Estimated distributions of the SNR")
	lines!(ax, xs, mixture_density(post_o, xs; snr = true); color = :black, label = "OSC")
	lines!(ax, xs, mixture_density(post_c, xs; snr = true); color = :grey, linewidth = 3, label = "Cochrane")
	axislegend(ax)
	f
end

# ╔═╡ ce0dc77d-7e12-4b5e-a7ea-e5e170f5fde9
md" ### Priors for covariance matrices: the LKJ distribution."

# ╔═╡ f0613892-6181-4e04-8aec-eb22a79653b1
md"
LKJ(1) is uniform over correlation matrices, but the marginal distribution of a single correlation concentrates toward zero as the dimension ``K`` grows, because of the positive-definite constraint. The marginal of one correlation is a beta``(\eta - 1 + K/2, \eta - 1 + K/2)`` distribution on ``(-1, 1)``. Sampling from the prior in Stan:
"

# ╔═╡ 8f2ee0c8-5d63-4322-9beb-c4648921287f
stan_lkj = "
data {
  int<lower=2> K;
  real<lower=0> eta;
}
parameters {
  corr_matrix[K] Omega;
}
model {
  Omega ~ lkj_corr(eta);
}
generated quantities {
  real r12 = Omega[1, 2];
}
";

# ╔═╡ a8fa306e-39b6-4c13-bb8b-3de87b4e3e9a
let
	m = StanModel("lkj", stan_lkj)
	f = Figure(; size = (1000, 330))
	for (i, K) in enumerate((2, 4, 10))
		r = posterior_df(stan(m, Sample(); data = (K = K, eta = 1.0), seed = K)).r12
		ax = Axis(f[1, i]; title = "LKJ(1), K = $K", xlabel = "correlation")
		hist!(ax, r; bins = 40, normalization = :pdf, color = (:steelblue, 0.5))
		a = K / 2
		xs = range(-0.99, 0.99; length = 200)
		lines!(ax, xs, pdf.(Beta(a, a), (xs .+ 1) ./ 2) ./ 2; color = :black)
	end
	f
end

# ╔═╡ Cell order:
# ╠═ebbf8926-09d4-4ed9-b612-6127166be59c
# ╠═4e285866-a3ea-420a-9720-f650c1ce5cf7
# ╠═6765236b-4664-439f-8b9e-f7d566ae6905
# ╟─dc457978-f3df-46c8-bfe6-e0e33e2933dd
# ╟─7d6b1eb8-6614-4370-bb18-c8572e7031e3
# ╠═650b8403-c766-4d08-b3a3-b1c547e26d2a
# ╟─22f20e6e-205b-4550-be98-e885d0e331df
# ╟─c3bd754e-c430-41e0-a9f7-96366c8e62e2
# ╟─71db8894-1610-4337-9150-683bf4c1205f
# ╠═55cc67e9-8a54-43df-a91f-caca384dcffa
# ╟─000ec1d9-2bb6-4dd8-a0de-524a4ec5bd18
# ╠═146cca41-8abc-48c9-be11-a672f8d97aec
# ╠═4f39e563-86d2-4c55-873c-1cd3c421d717
# ╟─1446f1ed-9109-45e1-bfc1-ca92e7e9ccc3
# ╠═17127ba8-6c31-4da3-8f74-4cf734bedba1
# ╠═3961cadc-d245-4ac3-a100-3404ac2743c3
# ╟─2f211740-8518-4661-a37a-ebaf5934f9bf
# ╠═243d825d-3f85-458e-b21c-88f1efb2ea3e
# ╠═d962d847-2ef4-40ba-a024-ab2027160c6b
# ╟─ccfc0ee2-c83d-43fb-ac32-a0f890e8bd35
# ╠═91e806de-30a2-46da-93da-a5c1191a706e
# ╟─0b3465ea-cf60-4d39-b071-d1ba3fb88509
# ╟─97c526be-53b3-450d-b4d1-699c70ba5b9b
# ╠═8c650c29-4218-4d80-8018-c60519389351
# ╟─a3ab213f-6595-4347-9c4f-a4377b834eee
# ╠═a9e4dbd5-e61c-4ae6-9f8b-2fd6b1a4c4c9
# ╟─53eb0e10-0106-4251-8a34-14c327811ce0
# ╠═9a5e4d5e-f29d-49bb-8c77-1202c82b2c2f
# ╠═b4618a7d-0ab2-4f31-a1ad-dc89b986969c
# ╟─9e12abfa-a642-419f-9d51-327bd71abc48
# ╠═a1c1f89c-19cd-4294-9249-f7b8da868209
# ╠═61368a74-165a-44b9-a8ac-e3eac49da694
# ╟─ce0dc77d-7e12-4b5e-a7ea-e5e170f5fde9
# ╟─f0613892-6181-4e04-8aec-eb22a79653b1
# ╠═8f2ee0c8-5d63-4322-9beb-c4648921287f
# ╠═a8fa306e-39b6-4c13-bb8b-3de87b4e3e9a
