### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 2784713d-40a6-4e44-97ee-fb2c7478d255
using Pkg

# ╔═╡ f818e743-a237-4d7f-8501-131a8a76e55c
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ edc6d0c1-18bd-4174-b9ba-99dc591143d2
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 554f1a45-7fd6-46f7-8af8-197cd49b05f8
md" ## Chapter 19.2 - Building up to a hierarchical model, coronavirus testing: a test with uncertain sensitivity and specificity."

# ╔═╡ d7b7e5b6-da47-4602-85ee-3bf3b014ee34
md" ##### Set page layout for notebook."

# ╔═╡ b6bb9c1b-6bd1-4221-b7a0-4b5e49e282db
notebook_layout()

# ╔═╡ 084bd5ce-77d9-46c2-bf01-a1aa275f861f
md"""
Sections 19.1 and 19.2 of the book (`coronavirus/coronavirus.R`): in April 2020, 50 of 3330 residents of Santa Clara County tested positive for SARS-CoV-2 antibodies. With uncertain specificity and sensitivity of the test, what do the data say about the prevalence?
"""

# ╔═╡ 35a826fb-65e6-4660-9987-0b2316fdada2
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

# ╔═╡ 5a58affc-b1f4-4bb0-8e56-ff6dc1542c1b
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

# ╔═╡ 7977f43e-c729-474e-b35c-a4a994ead3ac
md"
### A classical estimate

With a raw positive rate of 1.5%, specificity 99.5% and sensitivity 80%, the estimate of the prevalence is ``(p + \gamma - 1)/(\delta + \gamma - 1)``, and its standard error from the binomial standard error of ``p`` alone:
"

# ╔═╡ f2d04144-3092-483c-bf93-7ceacd691b77
let p = 50 / 3330, γ = 0.995, δ = 0.80
	(estimate = (p + γ - 1) / (δ + γ - 1), se = sqrt(p * (1 - p) / 3330) / (δ + γ - 1))
end

# ╔═╡ b299876d-ce2b-47fa-a286-5ed76f5aec11
md"
This ignores the uncertainty in the specificity and sensitivity, which matters a lot here: with a specificity of 98.5%, false positives alone could explain all positive tests.

### The model

``y \sim \text{binomial}(n, p)``, ``p = (1 - \gamma)(1 - \pi) + \delta \pi``, with ``y_\gamma`` negative results in ``n_\gamma`` tests of known negatives and ``y_\delta`` positive results in ``n_\delta`` tests of known positives, and uniform priors on ``\pi``, ``\gamma`` and ``\delta``. The program of the book's repository saves `log_lik`, the log likelihood of the new data, and `lprior`, the binomial likelihood of the calibration data that serves as the prior for ``\gamma`` and ``\delta``.
"

# ╔═╡ 4e55f289-ba9a-4e7c-94c6-484ea393a42a
stan_santa_clara = "
data {
  int<lower = 0> y_sample, n_sample, y_spec, n_spec, y_sens, n_sens;
}
parameters {
  real<lower=0, upper = 1> p, spec, sens;
}
transformed parameters {
  real p_sample = p * sens + (1 - p) * (1 - spec);
}
model {
  y_sample ~ binomial(n_sample, p_sample);
  y_spec ~ binomial(n_spec, spec);
  y_sens ~ binomial(n_sens, sens);
}
generated quantities {
  real log_lik = binomial_lpmf(y_sample | n_sample, p_sample);
  real lprior = binomial_lpmf(y_spec | n_spec, spec) +
       	        binomial_lpmf(y_sens | n_sens, sens);   
}
";

# ╔═╡ a9e875d7-c70f-4696-a41f-0aea26864cda
begin
	m_sc = StanModel("santa_clara", stan_santa_clara)
	data_apr11 = (y_sample = 50, n_sample = 3330, y_spec = 369 + 30, n_spec = 371 + 30, y_sens = 25 + 78, n_sens = 37 + 85)
	fit_1 = posterior_df(stan(m_sc, Sample(; num_samples = 10_000, num_warmup = 10_000); data = data_apr11, seed = 1234))
	DataFrame([(parameter = v, mean = mean(fit_1[:, v]), sd = std(fit_1[:, v]), q05 = quantile(fit_1[:, v], 0.05), q95 = quantile(fit_1[:, v], 0.95))
		for v in ["p", "spec", "sens", "p_sample"]])
end

# ╔═╡ 9b0b5853-ebae-4dbc-9043-951fa1acd83c
md" #### Figure 19.1: posterior draws of prevalence and specificity, and of prevalence, data of 11 April 2020."

# ╔═╡ 2306e702-9525-49dd-927e-0c15adf58557
let s = 1:40:nrow(fit_1)
	f = Figure(; size = (1000, 400))
	ax1 = Axis(f[1, 1]; xlabel = "Specificity, γ", ylabel = "Prevalence, π")
	scatter!(ax1, fit_1.spec[s], fit_1.p[s]; color = :black, markersize = 3)
	xlims!(ax1, nothing, 1); ylims!(ax1, 0, nothing)
	ax2 = Axis(f[1, 2]; xlabel = "Prevalence, π")
	hideydecorations!(ax2)
	hist!(ax2, fit_1.p; bins = range(0, 0.03; length = 30), color = :grey)
	f
end

# ╔═╡ bd9d47ee-3417-44bf-b8a9-ce4dd179cb7b
md"
The uncertainty in the prevalence is largely driven by the uncertainty in the specificity. The posterior has a hard bound at 0, so the shortest posterior interval is a better summary than a central interval. The book: (0, 1.8%).
"

# ╔═╡ b6b9a1d1-b2eb-4c82-8fd1-bd96e10ee688
(spin_p = spin(fit_1.p; lower = 0, upper = 1), central_95 = (quantile(fit_1.p, 0.025), quantile(fit_1.p, 0.975)))

# ╔═╡ 9b130727-c4e2-419c-a247-e6ce7fb9dcc2
md" #### Figure 19.2: power-scaling prior and likelihood sensitivity, ``\alpha = 0.5`` (blue), 1 (black), 2 (red)."

# ╔═╡ 3bc2d862-c509-4038-9618-45cf060d9611
powerscale_dens(fit_1, ["p", "sens", "spec"]; xlims = [(0, 0.03), (0.65, 0.95), (0.98, 1.0)])

# ╔═╡ 3321635b-4b13-482e-a509-1b7b50b4655d
md"
The likelihood of the new data is weakly informative and the prior (the calibration data) strongly informative about sensitivity and specificity; both are informative about the prevalence. That makes sense, as the calibration data are separate data about the test.

### The data of 27 April 2020

The revised report pooled more calibration studies: 3308 negatives of 3324 known negatives and 130 positives of 157 known positives.
"

# ╔═╡ 91689e14-dd1f-46a9-9d3b-c0643c582d86
begin
	data_apr27 = (y_sample = 50, n_sample = 3330, y_spec = 3308, n_spec = 3324, y_sens = 130, n_sens = 157)
	fit_2 = posterior_df(stan(m_sc, Sample(; num_samples = 10_000, num_warmup = 10_000); data = data_apr27, seed = 1234))
	(table = DataFrame([(parameter = v, mean = mean(fit_2[:, v]), sd = std(fit_2[:, v])) for v in ["p", "spec", "sens"]]),
	 spin_p = spin(fit_2.p; lower = 0, upper = 1))
end

# ╔═╡ da64e014-51cf-481d-a5a2-14bf7173033d
powerscale_dens(fit_2, ["p", "sens", "spec"]; xlims = [(0, 0.03), (0.7, 0.92), (0.99, 1.0)])

# ╔═╡ b93eed5c-04c6-415d-97f0-ae1b737a81f8
md"
With the pooled calibration data the specificity is much better determined, and the interval for the prevalence excludes 0. But pooling assumes that all calibration studies have the same specificity and sensitivity, which is the subject of the next notebook.
"

# ╔═╡ Cell order:
# ╠═2784713d-40a6-4e44-97ee-fb2c7478d255
# ╠═f818e743-a237-4d7f-8501-131a8a76e55c
# ╠═edc6d0c1-18bd-4174-b9ba-99dc591143d2
# ╟─554f1a45-7fd6-46f7-8af8-197cd49b05f8
# ╟─d7b7e5b6-da47-4602-85ee-3bf3b014ee34
# ╠═b6bb9c1b-6bd1-4221-b7a0-4b5e49e282db
# ╟─084bd5ce-77d9-46c2-bf01-a1aa275f861f
# ╠═35a826fb-65e6-4660-9987-0b2316fdada2
# ╠═5a58affc-b1f4-4bb0-8e56-ff6dc1542c1b
# ╟─7977f43e-c729-474e-b35c-a4a994ead3ac
# ╠═f2d04144-3092-483c-bf93-7ceacd691b77
# ╟─b299876d-ce2b-47fa-a286-5ed76f5aec11
# ╠═4e55f289-ba9a-4e7c-94c6-484ea393a42a
# ╠═a9e875d7-c70f-4696-a41f-0aea26864cda
# ╟─9b0b5853-ebae-4dbc-9043-951fa1acd83c
# ╠═2306e702-9525-49dd-927e-0c15adf58557
# ╟─bd9d47ee-3417-44bf-b8a9-ce4dd179cb7b
# ╠═b6b9a1d1-b2eb-4c82-8fd1-bd96e10ee688
# ╟─9b130727-c4e2-419c-a247-e6ce7fb9dcc2
# ╠═3bc2d862-c509-4038-9618-45cf060d9611
# ╟─3321635b-4b13-482e-a509-1b7b50b4655d
# ╠═91689e14-dd1f-46a9-9d3b-c0643c582d86
# ╠═da64e014-51cf-481d-a5a2-14bf7173033d
# ╟─b93eed5c-04c6-415d-97f0-ae1b737a81f8
