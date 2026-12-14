### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 859452ce-5120-48b5-bed3-fe7f05f8e12a
using Pkg

# ╔═╡ 19fc20a6-05b8-4a39-835d-78d9f1d71928
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 6134f0d8-01a5-40ac-af58-2d5a77db69b3
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ d6605e04-e695-4b7f-90fd-21ad49c438c9
md" ## Chapter 7.1 - Prediction, generalization, and causal inference: poststratification."

# ╔═╡ bc524d9e-e041-4ca7-9b9c-ae28004cbcc0
md" ##### Set page layout for notebook."

# ╔═╡ 9b5065b9-bf61-4dd4-b979-3caf2530ae26
notebook_layout()

# ╔═╡ d7863737-019f-470b-bd1e-22de6aeb4ae4
md"""
Section 7.1 of the book: average predictive comparisons (Figure 7.1, from `misc/chapter_07/section_07_01`) and multilevel regression and poststratification (MRP). The book's MRP example (school vouchers) uses survey data that are not in its repository, so the MRP part here is a small simulated example with a fictional poststratification table like Figures 7.4-7.6.
"""

# ╔═╡ d1c55d2d-ccb8-4f3b-a869-6098ac9997db
md" ### Average predictive comparisons: Figure 7.1."

# ╔═╡ 7d2b79b7-a60e-41fa-9d99-0fc9239f1594
md"
A logistic regression ``E(y | u, v) = \text{logit}^{-1}(v - 1)`` for ``u = 1`` and ``\text{logit}^{-1}(v - 2)`` for ``u = 0``. The predictive comparison of ``u`` averaged over the data values of ``v`` can differ a lot from the comparison at the average of ``v``. The book gets 0.03 versus 0.24 (left) and 0.11 versus 0.03 (right) for its random draws of ``v``.
"

# ╔═╡ cfcc6902-f585-490e-a269-d216afed2dd5
function apc_panel(ax, v)
	xs = range(-7, 8; length = 300)
	lines!(ax, xs, logistic.(xs .- 1); color = :black)
	lines!(ax, xs, logistic.(xs .- 2); color = :black)
	text!(ax, 1.2, 0.85; text = "u = 1"); text!(ax, 4.6, 0.88; text = "u = 0")
	scatter!(ax, v, fill(0.02, length(v)); marker = '|', markersize = 18, color = :black)
	ape = mean(logistic.(v .- 1) .- logistic.(v .- 2))
	pe_central = logistic(mean(v) - 1) - logistic(mean(v) - 2)
	text!(ax, 1.0, 0.5; text = "avg pred effect = $(round(ape; digits = 2))")
	text!(ax, 0.5, 0.3; text = "pred effect at E(v) = $(round(pe_central; digits = 2))")
	limits!(ax, -7, 8, 0, 1)
	(average_predictive_comparison = ape, comparison_at_mean_v = pe_central)
end;

# ╔═╡ ac5ddd7a-d5b1-4ede-8c8a-d458e2590db3
let
	rng = Xoshiro(1)
	f = Figure(; size = (1100, 420))
	left = apc_panel(Axis(f[1, 1]; xlabel = "v", ylabel = "E(y | u, v)"), [-2 .+ 0.7 .* randn(rng, 20); 5 .+ 0.7 .* randn(rng, 20)])
	right = apc_panel(Axis(f[1, 2]; xlabel = "v", ylabel = "E(y | u, v)"), [1.5 .+ 0.7 .* randn(rng, 20); -6 .+ 0.7 .* randn(rng, 20)])
	f
end

# ╔═╡ e6f6fc4b-78c3-4ae9-981b-46ada10cb842
md" ### Multilevel regression and poststratification: a simulated example."

# ╔═╡ 9b2a78fe-6106-408b-aed8-55c1d6560fbe
md"
A fictional population in 32 cells: 4 age groups × 4 education levels × 2 sexes, with known cell sizes ``N_j`` (the poststratification table, Figure 7.4), and a true probability of a binary opinion ``y = 1`` in each cell. A survey of 2000 people is drawn with nonresponse: older people respond much more often, so the sample does not look like the population, and since older people are less likely to say yes, the raw sample mean is biased.
"

# ╔═╡ 0252e7c4-a3af-4fcc-b523-2e5ce3c31c4d
begin
	ages = ["18-29", "30-44", "45-64", "65+"]
	educations = ["No HS", "HS only", "Some college", "College grad"]
	sexes = ["Male", "Female"]
	rng_pop = Xoshiro(2025)
	poststrat = DataFrame([(age = a, education = e, sex = s) for s in 1:2 for e in 1:4 for a in 1:4])
	poststrat.N = rand(rng_pop, 500:3000, nrow(poststrat))
	true_age = [0.6, 0.2, -0.2, -0.6]
	true_edu = [-0.5, -0.2, 0.2, 0.5]
	poststrat.p_true = logistic.(-0.2 .+ true_age[poststrat.age] .+ true_edu[poststrat.education] .+ 0.3 .* (poststrat.sex .== 2))
	poststrat.response_rate = logistic.(-3.5 .+ 0.8 .* poststrat.age)
	first(transform(poststrat, :age => ByRow(i -> ages[i]) => :age_group,
		:education => ByRow(i -> educations[i]) => :education_level,
		:sex => ByRow(i -> sexes[i]) => :sex_label)[:, [:age_group, :education_level, :sex_label, :N]], 6)
end

# ╔═╡ 37bcc950-234c-409c-b7a3-b4bfebbb47a4
begin
	# draw respondents with probability proportional to N_j × response rate
	w = poststrat.N .* poststrat.response_rate
	cells = [findfirst(cumsum(w) ./ sum(w) .>= u) for u in rand(rng_pop, 2000)]
	y_survey = rand(rng_pop, 2000) .< poststrat.p_true[cells]
	survey = combine(groupby(DataFrame(cell = cells, y = y_survey), :cell), nrow => :n, :y => sum => :y)
	survey = leftjoin(DataFrame(cell = 1:nrow(poststrat)), survey; on = :cell)
	survey.n = coalesce.(survey.n, 0); survey.y = coalesce.(survey.y, 0)
	sort!(survey, :cell)
	(respondents = sum(survey.n), empty_cells = count(==(0), survey.n),
	 share_young_sample = sum(survey.n[poststrat.age .== 1]) / 2000,
	 share_young_population = sum(poststrat.N[poststrat.age .== 1]) / sum(poststrat.N))
end

# ╔═╡ 3b653f6b-7af0-42b9-80c3-4f0f542668dc
md"
A multilevel logistic regression with varying intercepts for age and education and a coefficient for sex, fit to the counts in each cell. The generated quantities give the predicted probability ``\theta_j`` for every cell of the poststratification table, one value per posterior draw (Figure 7.6).
"

# ╔═╡ d02018fd-d0db-493a-9ff7-a2eabde3fbbe
stan_mrp = "
data {
  int<lower=1> J;
  array[J] int<lower=1, upper=4> age, edu;
  vector[J] female;
  array[J] int<lower=0> n, y;
}
parameters {
  real alpha;
  real beta_female;
  real<lower=0> sigma_age, sigma_edu;
  vector[4] z_age, z_edu;
}
transformed parameters {
  vector[4] a_age = sigma_age * z_age;
  vector[4] a_edu = sigma_edu * z_edu;
  vector[J] eta = alpha + a_age[age] + a_edu[edu] + beta_female * female;
}
model {
  alpha ~ normal(0, 2);
  beta_female ~ normal(0, 1);
  sigma_age ~ normal(0, 1);
  sigma_edu ~ normal(0, 1);
  z_age ~ std_normal();
  z_edu ~ std_normal();
  y ~ binomial_logit(n, eta);
}
generated quantities {
  vector[J] theta = inv_logit(eta);
}
";

# ╔═╡ a18873fd-d3b3-4227-afd5-cd7354c8067f
begin
	fit_mrp = stan(StanModel("mrp", stan_mrp), Sample(; delta = 0.95); seed = 1,
		data = (J = nrow(poststrat), age = poststrat.age, edu = poststrat.education,
			female = Float64.(poststrat.sex .== 2), n = survey.n, y = survey.y))
	theta = Matrix(select(posterior_df(fit_mrp), r"^theta\."))   # draws × cells
	fit_summary(fit_mrp, [:alpha, :beta_female, :sigma_age, :sigma_edu])[:, [:name, :Mean, :StdDev, :R_hat]]
end

# ╔═╡ 1965844f-40d7-4ebb-9969-a6031f071ba0
md"
Poststratification, equations (7.1) and (7.2): for each posterior draw, the population-weighted average of the cell probabilities, over the whole population or over a subgroup such as the 18-29 year olds. The quantiles of these draws give the uncertainty.
"

# ╔═╡ f0313a90-98d9-4fd5-b0c6-bd1dac353fb4
poststratify(theta, N, cells = trues(length(N))) = theta[:, cells] * N[cells] ./ sum(N[cells]);

# ╔═╡ ebc21518-b028-4739-9e22-796879a1e8b5
let
	rows = map([("everyone", trues(nrow(poststrat))), ("age 18-29", poststrat.age .== 1), ("age 65+", poststrat.age .== 4),
			("college graduates", poststrat.education .== 4)]) do (name, A)
		est = poststratify(theta, poststrat.N, A)
		(group = name,
		 truth = sum(poststrat.N[A] .* poststrat.p_true[A]) / sum(poststrat.N[A]),
		 raw_sample_mean = sum(survey.y[A]) / max(sum(survey.n[A]), 1),
		 mrp_median = median(est), mrp_q05 = quantile(est, 0.05), mrp_q95 = quantile(est, 0.95))
	end
	DataFrame(rows)
end

# ╔═╡ bf98ed6d-1125-42b5-9b20-55971117fa4f
md"
The raw sample mean is pulled toward the opinions of the over-represented older respondents; MRP corrects for this through the poststratification table, and its intervals propagate the posterior uncertainty. With one simulated survey, some 90% intervals will miss the truth: here the college graduates who responded happen to say yes more often than college graduates in the population (each of their cells lies above the diagonal in the left plot below), which no model of these data can detect. The young respondents are few (about 150 of 2000), so their estimate is uncertain.
"

# ╔═╡ b38c54bc-42c6-4cbf-a9c0-e42a3ed35e85
let
	est = [median(theta[:, j]) for j in 1:nrow(poststrat)]
	raw = survey.y ./ max.(survey.n, 1)
	f = Figure(; size = (1000, 420))
	ax = Axis(f[1, 1]; title = "Cell estimates against the truth", xlabel = "true Pr(y = 1) in cell", ylabel = "estimate")
	scatter!(ax, poststrat.p_true[survey.n .> 0], raw[survey.n .> 0]; color = :grey, label = "raw cell mean")
	scatter!(ax, poststrat.p_true, est; color = :red, label = "multilevel model")
	ablines!(ax, 0, 1; color = :black, linestyle = :dash)
	axislegend(ax; position = :lt)
	ax = Axis(f[1, 2]; title = "Population estimate", xlabel = "Pr(y = 1) in the population")
	hideydecorations!(ax)
	density!(ax, poststratify(theta, poststrat.N); color = (:red, 0.4))
	vlines!(ax, [sum(poststrat.N .* poststrat.p_true) / sum(poststrat.N)]; color = :black, label = "truth")
	vlines!(ax, [sum(survey.y) / sum(survey.n)]; color = :grey, linestyle = :dash, label = "raw sample mean")
	axislegend(ax)
	f
end

# ╔═╡ Cell order:
# ╠═859452ce-5120-48b5-bed3-fe7f05f8e12a
# ╠═19fc20a6-05b8-4a39-835d-78d9f1d71928
# ╠═6134f0d8-01a5-40ac-af58-2d5a77db69b3
# ╟─d6605e04-e695-4b7f-90fd-21ad49c438c9
# ╟─bc524d9e-e041-4ca7-9b9c-ae28004cbcc0
# ╠═9b5065b9-bf61-4dd4-b979-3caf2530ae26
# ╟─d7863737-019f-470b-bd1e-22de6aeb4ae4
# ╟─d1c55d2d-ccb8-4f3b-a869-6098ac9997db
# ╟─7d2b79b7-a60e-41fa-9d99-0fc9239f1594
# ╠═cfcc6902-f585-490e-a269-d216afed2dd5
# ╠═ac5ddd7a-d5b1-4ede-8c8a-d458e2590db3
# ╟─e6f6fc4b-78c3-4ae9-981b-46ada10cb842
# ╟─9b2a78fe-6106-408b-aed8-55c1d6560fbe
# ╠═0252e7c4-a3af-4fcc-b523-2e5ce3c31c4d
# ╠═37bcc950-234c-409c-b7a3-b4bfebbb47a4
# ╟─3b653f6b-7af0-42b9-80c3-4f0f542668dc
# ╠═d02018fd-d0db-493a-9ff7-a2eabde3fbbe
# ╠═a18873fd-d3b3-4227-afd5-cd7354c8067f
# ╟─1965844f-40d7-4ebb-9969-a6031f071ba0
# ╠═f0313a90-98d9-4fd5-b0c6-bd1dac353fb4
# ╠═ebc21518-b028-4739-9e22-796879a1e8b5
# ╟─bf98ed6d-1125-42b5-9b20-55971117fa4f
# ╠═b38c54bc-42c6-4cbf-a9c0-e42a3ed35e85
