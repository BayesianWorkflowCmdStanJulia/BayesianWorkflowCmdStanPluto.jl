### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 8bd132c7-d967-4944-b580-b01190799526
using Pkg

# ╔═╡ fdcb4113-6ff9-4da5-8141-0092b8bf4f9c
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 47d35ce1-70cd-4348-ae80-6d8e0eabe32d
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ d3160849-579c-49e7-938f-bb24757d6a19
md" ## Chapter 7.3 - Prediction, generalization, and causal inference: from inference to decision."

# ╔═╡ 0e5615f7-2ec1-449c-bce5-f5c558cb4e49
md" ##### Set page layout for notebook."

# ╔═╡ c7b7e74a-e497-4524-a6df-b6245de0a4a0
notebook_layout()

# ╔═╡ 9fd41436-d370-4846-abe9-ddd9e8a55e16
md"""
Section 7.3 of the book: posterior probabilities of the sign of an effect under flat and informative priors, an expected-value decision rule, and the ORBITA heart-stent study analyzed with a flat prior and with the default prior from the Cochrane database (Figure 5.4). None of this is in the book's code; it is written here from the text.
"""

# ╔═╡ 989b1ca8-401a-420e-a332-621048437de6
md" ### An estimate one standard error from zero."

# ╔═╡ f4ed6638-2193-43d4-a9f4-1554410487cb
md"
``\hat{\theta} = 0.1`` with standard error ``s = 0.1``. With a flat prior the posterior is normal(0.1, 0.1); with the prior ``\theta \sim \text{normal}(0, \sigma_0)`` it is normal with precision-weighted mean and variance. The book gives ``\Pr(\theta > 0)`` = 0.84 with the flat prior and ``\Phi(1/\sqrt{2})`` = 0.76 with ``\sigma_0 = 0.1``: odds of a positive effect of 5:1 and 3:1.
"

# ╔═╡ f394e136-8149-44e7-b1d8-ce14f6cf967c
function normal_posterior(θ_hat, s, σ0)
	isinf(σ0) && return Normal(θ_hat, s)
	prec = 1 / s^2 + 1 / σ0^2
	Normal((θ_hat / s^2) / prec, sqrt(1 / prec))
end;

# ╔═╡ a4f4a9fa-f4af-4986-8150-da2d4783fae5
DataFrame(map([Inf, 0.2, 0.1, 0.05]) do σ0
	post = normal_posterior(0.1, 0.1, σ0)
	p = 1 - cdf(post, 0)
	(prior_sd = σ0, posterior_mean = mean(post), posterior_sd = std(post), pr_positive = p, odds = p / (1 - p))
end)

# ╔═╡ ff5e34ef-d7ad-4c33-a266-9221fe6cf75d
md" ### Incorporating inferential uncertainty into decisions."

# ╔═╡ e00869d6-0a08-41a6-bae5-bcc49f3fbc0e
md"
In an A/B test, ``\theta`` is the gain in dollars per potential customer from switching to B; the switch would reach ``b`` customers and cost ``c``. Switching is worthwhile if the expected net gain ``b \, E(\theta | y) - c`` is positive. With an estimate of 0.05 ± 0.05 dollars, ``b`` = 100 000 customers and a few priors for the effect size:
"

# ╔═╡ 6a687ec8-b596-4bad-a1b6-be60b4ff163d
let
	b, c = 100_000, 1_500
	DataFrame(map([Inf, 0.1, 0.05, 0.02]) do σ0
		post = normal_posterior(0.05, 0.05, σ0)
		(prior_sd = σ0, E_theta = mean(post), expected_net_gain = b * mean(post) - c,
		 decision = b * mean(post) - c > 0 ? "switch to B" : "keep A", pr_theta_positive = 1 - cdf(post, 0))
	end)
end

# ╔═╡ 3a0913f0-044b-41d4-a56d-4a1607cc73f3
md"
The decision depends on the prior through ``E(\theta | y)``, not on whether the estimate is \"statistically significant\": none of these estimates is.
"

# ╔═╡ 371a29f3-c13c-4d1d-9f48-026475745f54
md" ### Example: the ORBITA heart-stent study."

# ╔═╡ 98e06ba8-e11a-448b-a31a-9623124c46e1
md"
An improved analysis of ORBITA gives an estimated increase in treadmill time of 21.3 seconds with standard error 12.6. With a flat prior, the book gives posterior probabilities 0.05, 0.71 and 0.24 that the effect is negative, between 0 and 30 seconds, and above 30 seconds:
"

# ╔═╡ 2aa66ba1-8bc4-4027-870f-865343531389
begin
	θ_hat, s_orbita = 21.3, 12.6
	flat = Normal(θ_hat, s_orbita)
	(negative = cdf(flat, 0), small = cdf(flat, 30) - cdf(flat, 0), large = 1 - cdf(flat, 30))
end

# ╔═╡ 4a46e2e8-0b04-404e-923e-2356c5d72379
md"
With the default prior for the signal-to-noise ratio from the Cochrane phase 3 trials, ``\theta / s \sim 0.42 \, \text{normal}(0, 1.5) + 0.58 \, \text{normal}(0, 3.5)``, combined with the normal likelihood in Stan. The book gets 0.07, 0.80 and 0.13.
"

# ╔═╡ aa9467b5-00da-4d03-b0f7-3508de41ac58
stan_orbita = "
data {
  real theta_hat;
  real<lower=0> s;
  vector<lower=0, upper=1>[2] w;
  vector<lower=0>[2] tau;
}
parameters {
  real snr;
}
transformed parameters {
  real theta = snr * s;
}
model {
  target += log_mix(w[1], normal_lpdf(snr | 0, tau[1]), normal_lpdf(snr | 0, tau[2]));
  theta_hat ~ normal(theta, s);
}
generated quantities {
  int negative = theta < 0;
  int small = theta >= 0 && theta <= 30;
  int large = theta > 30;
}
";

# ╔═╡ 4bae0b92-8391-427e-a96c-19711d8f7f46
begin
	fit_orbita = stan(StanModel("orbita", stan_orbita), Sample(; num_samples = 10_000); seed = 1,
		data = (theta_hat = θ_hat, s = s_orbita, w = [0.42, 0.58], tau = [1.5, 3.5]))
	post_orbita = posterior_df(fit_orbita)
	(negative = mean(post_orbita.negative), small = mean(post_orbita.small), large = mean(post_orbita.large),
	 theta_mean = mean(post_orbita.theta), theta_sd = std(post_orbita.theta))
end

# ╔═╡ e0e8a8f9-397e-4f63-ae97-fa950030c558
md"
A check by exact computation: with ``z = \hat{\theta}/s``, each mixture component gives a normal posterior for the SNR, ``\text{normal}(z \tau_i^2/(\tau_i^2 + 1), \sqrt{\tau_i^2/(\tau_i^2 + 1)})``, with weights proportional to ``w_i \, \text{normal}(z | 0, \sqrt{\tau_i^2 + 1})``.
"

# ╔═╡ b42ad31f-3a19-4d81-9416-2824ba2b5d1a
let
	z = θ_hat / s_orbita
	w, τ = [0.42, 0.58], [1.5, 3.5]
	q = w .* pdf.(Normal.(0, sqrt.(τ .^ 2 .+ 1)), z); q ./= sum(q)
	comps = Normal.(s_orbita .* z .* τ .^ 2 ./ (τ .^ 2 .+ 1), s_orbita .* sqrt.(τ .^ 2 ./ (τ .^ 2 .+ 1)))
	post = MixtureModel(comps, q)
	(posterior_weights = q, negative = cdf(post, 0), small = cdf(post, 30) - cdf(post, 0), large = 1 - cdf(post, 30))
end

# ╔═╡ 9248d4e2-a08e-4a7d-a19b-02644acaf3f3
let
	θ = range(-40, 80; length = 400)
	f = Figure(; size = (800, 350))
	ax = Axis(f[1, 1]; xlabel = "Average treatment effect on treadmill time (seconds)")
	hideydecorations!(ax)
	lines!(ax, θ, pdf.(flat, θ); color = :grey, label = "flat prior")
	density!(ax, post_orbita.theta; color = (:red, 0.3), strokecolor = :red, strokewidth = 1, label = "Cochrane default prior")
	vlines!(ax, [0, 30]; color = :black, linestyle = :dash)
	axislegend(ax)
	f
end

# ╔═╡ b6fa52ec-b30f-42d0-854a-43644fd12fcc
md"
Both analyses assign the highest probability to a small positive effect, a better summary than calling the study a null finding.
"

# ╔═╡ Cell order:
# ╠═8bd132c7-d967-4944-b580-b01190799526
# ╠═fdcb4113-6ff9-4da5-8141-0092b8bf4f9c
# ╠═47d35ce1-70cd-4348-ae80-6d8e0eabe32d
# ╟─d3160849-579c-49e7-938f-bb24757d6a19
# ╟─0e5615f7-2ec1-449c-bce5-f5c558cb4e49
# ╠═c7b7e74a-e497-4524-a6df-b6245de0a4a0
# ╟─9fd41436-d370-4846-abe9-ddd9e8a55e16
# ╟─989b1ca8-401a-420e-a332-621048437de6
# ╟─f4ed6638-2193-43d4-a9f4-1554410487cb
# ╠═f394e136-8149-44e7-b1d8-ce14f6cf967c
# ╠═a4f4a9fa-f4af-4986-8150-da2d4783fae5
# ╟─ff5e34ef-d7ad-4c33-a266-9221fe6cf75d
# ╟─e00869d6-0a08-41a6-bae5-bcc49f3fbc0e
# ╠═6a687ec8-b596-4bad-a1b6-be60b4ff163d
# ╟─3a0913f0-044b-41d4-a56d-4a1607cc73f3
# ╟─371a29f3-c13c-4d1d-9f48-026475745f54
# ╟─98e06ba8-e11a-448b-a31a-9623124c46e1
# ╠═2aa66ba1-8bc4-4027-870f-865343531389
# ╟─4a46e2e8-0b04-404e-923e-2356c5d72379
# ╠═aa9467b5-00da-4d03-b0f7-3508de41ac58
# ╠═4bae0b92-8391-427e-a96c-19711d8f7f46
# ╟─e0e8a8f9-397e-4f63-ae97-fa950030c558
# ╠═b42ad31f-3a19-4d81-9416-2824ba2b5d1a
# ╠═9248d4e2-a08e-4a7d-a19b-02644acaf3f3
# ╟─b6fa52ec-b30f-42d0-854a-43644fd12fcc
