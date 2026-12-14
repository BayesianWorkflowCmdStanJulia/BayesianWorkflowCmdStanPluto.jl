### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 2a3e1c45-6cfc-4ee5-b928-82f6a39d1ad4
using Pkg

# ╔═╡ cdcc8795-9d49-4003-9f7a-c77c0e0e7258
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 488186ae-bd92-41f9-91de-44d9e4dcd5e6
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ e81ed329-501e-46b0-ac2f-deb1d01da131
md" ## Chapter 15.1 - Statistical modeling as software development: writing code for single or multiple uses."

# ╔═╡ c8865361-42bb-479e-a918-399ab07f7c7d
md" ##### Set page layout for notebook."

# ╔═╡ 5e891f6e-3d89-4ffa-aec4-315c00b5f544
notebook_layout()

# ╔═╡ 45fc3c97-3d99-4d0a-bc86-73265c9e2013
md"""
Chapter 15 of the book has no code. Section 15.1 distinguishes a method that works once for one problem, one we can use in our own applied research, and one that can be used by strangers in unforeseen settings. Code and models developed in one setting get used "off label" elsewhere, and at each step away from the original use new problems can arise: the book's examples are a logarithm that fails on negative data, and a prior whose strength changes with the dimension of the problem. This notebook works through a single-use Stan program against a general one, both of the book's examples, and a notebook line turned into a function that says what it does and which inputs it accepts. Any code is implicitly bounded by the cases where it should be applied, and we understand code by breaking it.
"""

# ╔═╡ 08a0c25b-3199-4f19-9faf-0d3b8d91085c
md" ### A single-use Stan program."

# ╔═╡ 5ccddd38-7a53-4ea2-90c4-ac85ea70e8be
md"
A model for 20 exam scores, written for exactly this dataset: the number of observations and the prior are part of the program.
"

# ╔═╡ 1942a5c3-fd02-4587-b80c-d34af040af17
stan_single = "
data {
  vector[20] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(50, 10);
  sigma ~ exponential(0.1);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ 94e03131-92c2-492d-b973-f6de6bdbb1db
md"
The same model written for more than one use: the size of the data and the prior parameters are data, and the declarations state the constraints.
"

# ╔═╡ 0e6ac80c-e087-46cf-b412-b46e228c831d
stan_general = "
data {
  int<lower=0> N;
  vector[N] y;
  real mu_prior_mean;
  real<lower=0> mu_prior_sd;
  real<lower=0> sigma_prior_rate;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(mu_prior_mean, mu_prior_sd);
  sigma ~ exponential(sigma_prior_rate);
  y ~ normal(mu, sigma);
}
";

# ╔═╡ 18a6cb0e-6d32-4f3b-aa8c-523f547d516b
begin
	y_exam = 62 .+ 12 .* randn(Xoshiro(1501), 20)
	m_single = StanModel("single_use_1501", stan_single)
	m_general = StanModel("general_1501", stan_general)
	fit_single = stan(m_single, Sample(); data = (y = y_exam,), seed = 1)
	fit_exam = stan(m_general, Sample();
		data = (N = 20, y = y_exam, mu_prior_mean = 50, mu_prior_sd = 10, sigma_prior_rate = 0.1), seed = 1)
	ps, pg = posterior_df(fit_single), posterior_df(fit_exam)
	DataFrame(program = ["single use", "general"],
		mean_mu = [mean(ps.mu), mean(pg.mu)], sd_mu = [std(ps.mu), std(pg.mu)],
		mean_sigma = [mean(ps.sigma), mean(pg.sigma)], sd_sigma = [std(ps.sigma), std(pg.sigma)])
end

# ╔═╡ 2a8eb644-32d4-4833-a38d-cae2af4878f7
md"
For the exam data the two programs define the same posterior and give the same results (with the same seed and the same log density, typically draw for draw). The difference shows when the code is used again, here for 35 heights in centimeters with a prior centered at 170 cm. The single-use program cannot take the new data without being edited:
"

# ╔═╡ 1b569bdd-22cd-42c9-a024-538b58bbc4d9
y_height = 172 .+ 9 .* randn(Xoshiro(1502), 35);

# ╔═╡ bf021030-6d8d-4ca6-b69b-eb9e00a296e7
try
	stan(m_single, Sample(); data = (y = y_height,), seed = 1)
	"no error"
catch e
	Base.Text(first(sprint(showerror, e), 400))
end

# ╔═╡ b67d4eab-790b-47f7-8eb9-75b7ec251343
md"
Editing it would mean changing three numbers, one of which (the prior scale for ``\mu``) is easy to forget, and the result would be a second copy to keep in sync with the first. The general program only needs new data (it is compiled again here under another name, so the two fits keep separate output files):
"

# ╔═╡ ce3027b1-1526-4010-822b-c4b1ecda101d
fit_height = stan(StanModel("general_1501_heights", stan_general), Sample();
	data = (N = 35, y = y_height, mu_prior_mean = 170, mu_prior_sd = 20, sigma_prior_rate = 0.1), seed = 1);

# ╔═╡ 07b5e646-ef5f-4f7c-bc6a-884e3380cdd6
md" ### Off-label use: a logarithm."

# ╔═╡ 51cb5a6e-8f8c-4bd9-99a5-81ca6c448e1d
md"
A function written for analyses of positive measurements (incomes, concentrations, reaction times) works on the log scale:
"

# ╔═╡ b8740ab3-25a8-48c2-a785-dd44ab38d016
log_scale_summary_v1(y) = (mean_log = mean(log.(y)), sd_log = std(log.(y)), geometric_mean = exp(mean(log.(y))));

# ╔═╡ c744086d-1ee0-4372-b7c7-0509ccdd2a1c
md"
Applied off label, to data that can be zero (a count, a measurement below the detection limit) or negative (a change score), it fails in two different ways: a zero gives ``-\infty`` and a result without an error, a negative value stops with a `DomainError`.
"

# ╔═╡ 200befe3-a523-4fb6-a874-32671d0e58af
DataFrame(map([("positive", [2.0, 5, 3, 8]), ("with a zero", [2.0, 0, 3, 8]), ("with a negative value", [2.0, -1, 3, 8])]) do (name, y)
	result = try
		string(map(x -> round(x; digits = 3), log_scale_summary_v1(y)))
	catch e
		sprint(showerror, e)[1:min(end, 90)]
	end
	(data = name, result = result)
end)

# ╔═╡ 92562df7-6801-4a92-a9f4-8fcb351327a1
md"
The silent failure is the dangerous one: ``-\infty`` (or `NaN` after further arithmetic) percolates into later steps, or into a Stan fit as a puzzling error. A version for wider use states its domain and refuses input outside it; what to do with zeros (drop them, add a constant, use a different model) is a modeling decision that belongs to the user, not something to decide silently inside the function.
"

# ╔═╡ 88b747e5-d00d-4e76-9b70-62f56f6dca3c
"""
    log_scale_summary(y)

Mean and sd of `log.(y)` and the geometric mean of `y`. All values of `y`
must be positive and finite; zeros and negative values give an `ArgumentError`.
"""
function log_scale_summary(y)
	all(x -> isfinite(x) && x > 0, y) || throw(ArgumentError(
		"log_scale_summary needs positive, finite values; got minimum $(minimum(y)). Decide how zeros or negative values should be handled before taking logs."))
	ly = log.(y)
	(mean_log = mean(ly), sd_log = std(ly), geometric_mean = exp(mean(ly)))
end;

# ╔═╡ 21e724a2-832d-4943-bc54-8e6b9531e064
try
	log_scale_summary([2.0, 0, 3, 8])
catch e
	Base.Text(sprint(showerror, e))
end

# ╔═╡ cfd7c9c2-b235-4cb8-9b97-44d559b4ed9a
md" ### A prior whose strength changes with the dimension."

# ╔═╡ 1735069a-aa6b-455f-8591-f09f9a62ac6d
md"
A logistic regression with ``K`` standardized predictors and the default-looking prior ``\beta_k \sim \text{normal}(0, 1)`` for every coefficient. With one predictor the prior is weak. But the linear predictor ``\eta = \sum_k \beta_k x_k`` has prior sd ``\sqrt{K}``, so with many predictors the same per-coefficient prior says that almost every probability is close to 0 or 1, a strong and probably unintended statement. The prior predictive distribution of ``\Pr(y = 1)`` for one observation:
"

# ╔═╡ 5409e17f-f253-4f3e-8e7e-2730216748b0
prior_dimension = let rng = Xoshiro(1503)
	DataFrame(map([1, 5, 20, 100]) do K
		p = map(1:20_000) do _
			logistic(dot(randn(rng, K), randn(rng, K)))
		end
		(K = K, prior_sd_eta = sqrt(K), share_below_0_01_or_above_0_99 = mean((p .< 0.01) .| (p .> 0.99)),
		 share_between_0_2_and_0_8 = mean(0.2 .< p .< 0.8))
	end)
end

# ╔═╡ 66fcb8ce-3a19-46de-ad48-8a947038ce54
let
	fig = Figure(; size = (1000, 350))
	for (i, K) in enumerate([1, 5, 20, 100])
		rng = Xoshiro(1503 + K)
		p = [logistic(dot(randn(rng, K), randn(rng, K))) for _ in 1:20_000]
		ax = Axis(fig[1, i]; title = "K = $K", xlabel = "prior Pr(y = 1)")
		hist!(ax, p; bins = 40)
	end
	fig
end

# ╔═╡ 42ef0a86-143a-4a09-8c79-10d0a7da396d
md"
The same code, written and checked for a model with a few predictors, behaves differently when it is reused with many. Scaling the prior with the dimension, for example ``\beta_k \sim \text{normal}(0, 1/\sqrt{K})``, keeps the prior on ``\eta`` the same for every ``K``; priors on derived quantities such as ``R^2`` are another way (see Sections 5.6 and 5.9 on prior distributions and prior predictive checking). Prior predictive checks like this one are how such problems are found.
"

# ╔═╡ 9ac1e235-970d-4b4a-b74a-717fded72e25
md" ### From a notebook cell to a function."

# ╔═╡ 3d2ab144-1895-4581-b170-411ad7daab65
md"
The same holds for the Julia code around the fits. To answer one question, a line in a cell is enough, here a 90% interval for ``\mu`` in the exam fit:
"

# ╔═╡ e0fc4fdb-b804-4a13-92ed-14c1ffe09850
quantile(posterior_df(fit_exam).mu, [0.05, 0.5, 0.95])

# ╔═╡ c2bb2f69-436b-40ea-896f-79884242518d
md"
Used for several fits and parameters, the line becomes a function with a docstring, keyword arguments with defaults, and checks that turn mistakes into clear errors:
"

# ╔═╡ 14c5df0e-5c3c-4650-a501-b18c4edd8e77
"""
    interval_table(fit, pars; prob = 0.9)

Posterior median and central `prob` interval of each parameter in `pars`
(Symbols or Strings) for a CmdStan.jl fit, as a `DataFrame`.
"""
function interval_table(fit, pars; prob = 0.9)
	0 < prob < 1 || throw(ArgumentError("prob must be between 0 and 1, got $prob"))
	post = posterior_df(fit)
	unknown = setdiff(string.(pars), names(post))
	isempty(unknown) || throw(ArgumentError("not in the fit: $(join(unknown, ", "))"))
	a = (1 - prob) / 2
	DataFrame(map(string.(pars)) do p
		v = post[!, p]
		(parameter = p, median = median(v), lower = quantile(v, a), upper = quantile(v, 1 - a))
	end)
end;

# ╔═╡ c0f1b902-d324-4e31-b3b7-ac938d51e951
vcat(
	insertcols!(interval_table(fit_exam, [:mu, :sigma]), 1, :data => "exam"),
	insertcols!(interval_table(fit_height, [:mu, :sigma]; prob = 0.5), 1, :data => "height (50%)"))

# ╔═╡ f0ea6687-99d4-4c7d-9b6e-da82d1e927bf
try
	interval_table(fit_exam, [:mu, :tau])
catch e
	Base.Text(sprint(showerror, e))
end

# ╔═╡ 21477ea4-cdaf-46e7-ae45-eee9fc8564ba
md"
A function that is used in more than one notebook moves into the support package of this project, where it is tested once (`test/` in `BayesianWorkflowCmdStanPlutoSupport`) instead of being copied: `posterior_df`, `fit_summary` and the SBC helpers of Chapter 14 went that way. Not every cell needs this. Generalizing code that is run once costs time and adds options nobody uses; the point is to notice when code starts being reused, and to generalize it then rather than make a second copy.
"

# ╔═╡ Cell order:
# ╠═2a3e1c45-6cfc-4ee5-b928-82f6a39d1ad4
# ╠═cdcc8795-9d49-4003-9f7a-c77c0e0e7258
# ╠═488186ae-bd92-41f9-91de-44d9e4dcd5e6
# ╟─e81ed329-501e-46b0-ac2f-deb1d01da131
# ╟─c8865361-42bb-479e-a918-399ab07f7c7d
# ╠═5e891f6e-3d89-4ffa-aec4-315c00b5f544
# ╟─45fc3c97-3d99-4d0a-bc86-73265c9e2013
# ╟─08a0c25b-3199-4f19-9faf-0d3b8d91085c
# ╟─5ccddd38-7a53-4ea2-90c4-ac85ea70e8be
# ╠═1942a5c3-fd02-4587-b80c-d34af040af17
# ╟─94e03131-92c2-492d-b973-f6de6bdbb1db
# ╠═0e6ac80c-e087-46cf-b412-b46e228c831d
# ╠═18a6cb0e-6d32-4f3b-aa8c-523f547d516b
# ╟─2a8eb644-32d4-4833-a38d-cae2af4878f7
# ╠═1b569bdd-22cd-42c9-a024-538b58bbc4d9
# ╠═bf021030-6d8d-4ca6-b69b-eb9e00a296e7
# ╟─b67d4eab-790b-47f7-8eb9-75b7ec251343
# ╠═ce3027b1-1526-4010-822b-c4b1ecda101d
# ╟─07b5e646-ef5f-4f7c-bc6a-884e3380cdd6
# ╟─51cb5a6e-8f8c-4bd9-99a5-81ca6c448e1d
# ╠═b8740ab3-25a8-48c2-a785-dd44ab38d016
# ╟─c744086d-1ee0-4372-b7c7-0509ccdd2a1c
# ╠═200befe3-a523-4fb6-a874-32671d0e58af
# ╟─92562df7-6801-4a92-a9f4-8fcb351327a1
# ╠═88b747e5-d00d-4e76-9b70-62f56f6dca3c
# ╠═21e724a2-832d-4943-bc54-8e6b9531e064
# ╟─cfd7c9c2-b235-4cb8-9b97-44d559b4ed9a
# ╟─1735069a-aa6b-455f-8591-f09f9a62ac6d
# ╠═5409e17f-f253-4f3e-8e7e-2730216748b0
# ╠═66fcb8ce-3a19-46de-ad48-8a947038ce54
# ╟─42ef0a86-143a-4a09-8c79-10d0a7da396d
# ╟─9ac1e235-970d-4b4a-b74a-717fded72e25
# ╟─3d2ab144-1895-4581-b170-411ad7daab65
# ╠═e0fc4fdb-b804-4a13-92ed-14c1ffe09850
# ╟─c2bb2f69-436b-40ea-896f-79884242518d
# ╠═14c5df0e-5c3c-4650-a501-b18c4edd8e77
# ╠═c0f1b902-d324-4e31-b3b7-ac938d51e951
# ╠═f0ea6687-99d4-4c7d-9b6e-da82d1e927bf
# ╟─21477ea4-cdaf-46e7-ae45-eee9fc8564ba
