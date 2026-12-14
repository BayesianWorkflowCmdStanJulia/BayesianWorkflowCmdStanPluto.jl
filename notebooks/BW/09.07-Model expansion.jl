### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 78ce5d97-850d-49ac-a887-c43f513ac8d2
using Pkg

# ╔═╡ 164d58b7-b22c-4bab-ad91-1082182fcb43
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 045ceeb6-5878-4727-9c93-0f7798ee9b54
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ bafdf489-0751-4244-809f-a10842fb5ef1
md" ## Chapter 9.7 - Comparing and improving models: model expansion."

# ╔═╡ a14bcd90-a6c3-4ab9-99e4-596946a09077
md" ##### Set page layout for notebook."

# ╔═╡ b2cecd1a-5d2e-49d8-97ee-2594f5a9b7dd
notebook_layout()

# ╔═╡ 1b3110a0-1e4e-4e0b-bc68-c59e35664940
md"""
Section 9.7 of the book: building a multilevel model one level at a time (complete pooling, no pooling, varying intercepts, varying intercepts and slopes) for the sleep study, the t distribution as a continuous expansion of the normal model, and prior predictive consistency of an R2D2 prior on regression coefficients. Not in the book's code.
"""

# ╔═╡ ed7c44e1-8dcf-4eb0-9cc1-846f83c3e040
md" ### Building up a multilevel model."

# ╔═╡ 971fbd63-d2e4-489e-a006-21ee98600e36
begin
	sleep = filter(:days => >=(2), CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame))
	subjects = unique(sleep.subj)
	sleep_data = (N = nrow(sleep), J = length(subjects), subj = indexin(sleep.subj, subjects),
		days = Float64.(sleep.days .- 2), y = Float64.(sleep.reaction))
end;

# ╔═╡ d72d1077-d5d8-4cb1-9f08-6f25325d781a
md"
Complete pooling and no pooling (a separate least squares line for each subject) are quick to compute; the multilevel models with normal and t data models are fit in Stan, with the same priors as in Section 9.4.
"

# ╔═╡ 87e337ac-acf5-4039-aa36-160d3bbff9ad
stan_sleep_ml = "
data {
  int<lower=0> N, J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] days;
  vector[N] y;
  int<lower=1, upper=2> varying;    // 1: intercept, 2: intercept and slope
  int<lower=0, upper=1> student;
}
parameters {
  real Intercept;
  real b;
  real<lower=0> sigma;
  array[student] real<lower=1> nu;
  vector<lower=0>[varying] sd_subj;
  matrix[varying, J] z;
  cholesky_factor_corr[2] L;
}
transformed parameters {
  matrix[J, 2] r = rep_matrix(0, J, 2);
  if (varying == 1) r[:, 1] = (sd_subj[1] * z[1])';
  if (varying == 2) r = (diag_pre_multiply(sd_subj, L) * z)';
}
model {
  vector[N] mu = Intercept + r[subj, 1] + (b + r[subj, 2]) .* days;
  Intercept ~ student_t(3, 290, 60);
  b ~ normal(0, 50);
  sigma ~ normal(0, 60);
  nu ~ gamma(2, 0.1);
  sd_subj ~ normal(0, 60);
  to_vector(z) ~ std_normal();
  L ~ lkj_corr_cholesky(1);
  if (student) y ~ student_t(nu[1], mu, sigma);
  else y ~ normal(mu, sigma);
}
generated quantities {
  vector[J] subject_slope = b + r[:, 2];
}
";

# ╔═╡ b300e2a8-0922-4a50-905b-66cbf66af8ed
begin
	m_ml = StanModel("sleep_ml", stan_sleep_ml)
	fits_ml = Dict("$(v == 1 ? "M2" : "M3")$(t == 1 ? "t" : "")" =>
		posterior_df(stan(m_ml, Sample(; delta = 0.95); seed = 1, data = merge(sleep_data, (varying = v, student = t))))
		for v in 1:2, t in 0:1)
	no_pool = [let d = sleep[sleep.subj .== s, :]; (hcat(ones(nrow(d)), d.days .- 2) \ Float64.(d.reaction))[2] end for s in subjects]
	complete_pool = (hcat(ones(sleep_data.N), sleep_data.days) \ sleep_data.y)[2]
end;

# ╔═╡ f0dd9873-3269-43c2-88a5-b8216652f49e
let
	partial = [mean(fits_ml["M3"][:, "subject_slope.$j"]) for j in 1:length(subjects)]
	partial_t = [mean(fits_ml["M3t"][:, "subject_slope.$j"]) for j in 1:length(subjects)]
	o = sortperm(no_pool)
	f = Figure(; size = (800, 450))
	ax = Axis(f[1, 1]; xlabel = "Subject (ordered by no-pooling slope)", ylabel = "Slope (ms per day)",
		xticks = (1:length(subjects), subjects[o]), xticklabelrotation = π / 3)
	hlines!(ax, [complete_pool]; color = :grey, linestyle = :dash, label = "complete pooling (M1)")
	scatter!(ax, 1:length(subjects), no_pool[o]; color = :black, label = "no pooling")
	scatter!(ax, 1:length(subjects), partial[o]; color = :blue, marker = :diamond, label = "varying slopes, normal (M3)")
	scatter!(ax, 1:length(subjects), partial_t[o]; color = :red, marker = :xcross, label = "varying slopes, t (M3t)")
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 7bb85f07-acee-479b-a119-66baee295b1a
md"
Each step adds one feature that can be checked: the varying-slope models pull the no-pooling slopes toward the average, most for the extreme subjects. Model M2 (varying intercepts only) has the common slope:
"

# ╔═╡ 77a34c0a-6d1a-4ed1-9382-91720533272a
DataFrame([(model = k, slope = mean(p.b), sd_intercepts = mean(p[:, "sd_subj.1"]),
	sd_slopes = k in ("M3", "M3t") ? mean(p[:, "sd_subj.2"]) : missing, sigma = mean(p.sigma)) for (k, p) in [(k, fits_ml[k]) for k in sort(collect(keys(fits_ml)))]])

# ╔═╡ f6992dcc-73a2-48dd-b543-ca173dd1acec
md" ### Continuous model expansion: the normal model inside the t model."

# ╔═╡ 13355c84-60be-41ef-8762-971d11350045
md"
Instead of choosing between a normal and a long-tailed data model, the t model contains the normal as the limit ``\nu \to \infty``; its posterior for ``\nu`` tells how far from normal the data are:
"

# ╔═╡ d69668b4-7abb-434e-adcb-344c891426cd
let
	ν = fits_ml["M3t"][:, "nu.1"]
	f = Figure(; size = (600, 300))
	ax = Axis(f[1, 1]; xlabel = "ν (degrees of freedom), model M3t")
	hist!(ax, ν; bins = 50, color = (:steelblue, 0.7)); hideydecorations!(ax)
	display(f)
	(median = median(ν), q05 = quantile(ν, 0.05), q95 = quantile(ν, 0.95))
end

# ╔═╡ 045cfcd4-cea8-4968-b394-de89796cfbd7
md" ### Prior predictive consistency: independent normal priors versus R2D2."

# ╔═╡ 046f1b48-41cb-4978-886e-c4894329d975
md"
As predictors are added, independent normal(0, 1) priors on standardized coefficients push the prior on ``R^2`` toward 1 (Figure 8.13). An R2D2 prior (Zhang et al. 2022) puts the prior on ``R^2`` directly, here ``R^2 \sim \text{beta}(1, 2)`` (mean 1/3), and divides the explained variance ``\sigma^2 R^2/(1 - R^2)`` among the coefficients with a Dirichlet(1, ..., 1) split, so the prior on ``R^2`` stays the same for any number of predictors:
"

# ╔═╡ 625fa447-6142-41a3-919c-3deb9c3257c3
function prior_R2(draw; p, n = 500, S = 4000, rng = Xoshiro(7))
	X = randn(rng, n, p)
	map(1:S) do _
		β = draw(rng, p)
		μ = X * β
		var(μ) / (var(μ) + 1)          # σ = 1
	end
end;

# ╔═╡ 00cda101-b2fc-44d4-9f19-3a8224b74003
let
	normal_prior(rng, p) = randn(rng, p)
	r2d2(rng, p) = (R2 = rand(rng, Beta(1, 2)); φ = rand(rng, Dirichlet(p, 1.0)); sqrt.(R2 / (1 - R2) .* φ) .* randn(rng, p))
	f = Figure(; size = (1000, 450))
	for (i, (label, draw)) in enumerate([("normal(0, 1) on each coefficient", normal_prior), ("R2D2, R² ~ beta(1, 2)", r2d2)])
		for (j, p) in enumerate([2, 10, 50])
			ax = Axis(f[i, j]; title = "$label, $p predictors", titlesize = 12, xlabel = "R²")
			hist!(ax, prior_R2(draw; p); bins = 40, color = (:steelblue, 0.7))
			hideydecorations!(ax); xlims!(ax, 0, 1)
		end
	end
	f
end

# ╔═╡ Cell order:
# ╠═78ce5d97-850d-49ac-a887-c43f513ac8d2
# ╠═164d58b7-b22c-4bab-ad91-1082182fcb43
# ╠═045ceeb6-5878-4727-9c93-0f7798ee9b54
# ╟─bafdf489-0751-4244-809f-a10842fb5ef1
# ╟─a14bcd90-a6c3-4ab9-99e4-596946a09077
# ╠═b2cecd1a-5d2e-49d8-97ee-2594f5a9b7dd
# ╟─1b3110a0-1e4e-4e0b-bc68-c59e35664940
# ╟─ed7c44e1-8dcf-4eb0-9cc1-846f83c3e040
# ╠═971fbd63-d2e4-489e-a006-21ee98600e36
# ╟─d72d1077-d5d8-4cb1-9f08-6f25325d781a
# ╠═87e337ac-acf5-4039-aa36-160d3bbff9ad
# ╠═b300e2a8-0922-4a50-905b-66cbf66af8ed
# ╠═f0dd9873-3269-43c2-88a5-b8216652f49e
# ╟─7bb85f07-acee-479b-a119-66baee295b1a
# ╠═77a34c0a-6d1a-4ed1-9382-91720533272a
# ╟─f6992dcc-73a2-48dd-b543-ca173dd1acec
# ╟─13355c84-60be-41ef-8762-971d11350045
# ╠═d69668b4-7abb-434e-adcb-344c891426cd
# ╟─045cfcd4-cea8-4968-b394-de89796cfbd7
# ╟─046f1b48-41cb-4978-886e-c4894329d975
# ╠═625fa447-6142-41a3-919c-3deb9c3257c3
# ╠═00cda101-b2fc-44d4-9f19-3a8224b74003
