### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 58500e26-1181-4522-ad07-b43dfdcc4dd8
using Pkg

# ╔═╡ 46ff49bf-c4b0-43bf-a4a3-edc41c480bdf
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 76a766b9-02de-4d81-ae8c-83e76f734022
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 78ca8170-e3d2-4d7d-a1e1-44eb76b0c6f9
md" ## Chapter 29.4-29.5 - Sampling problems with latent variables, no vehicles in the park: centered parameterization and comparison to lme4."

# ╔═╡ 91c216ee-e2e8-4733-a1e6-605f5dce53a7
md" ##### Set page layout for notebook."

# ╔═╡ b6c41d64-d448-45c6-bbcf-9a174092de45
notebook_layout()

# ╔═╡ 5033cbe2-dd95-4d25-a221-7181bb8ce5dc
md"""
With sum-to-zero constraints, the centered parameterization and centered predictors the model samples well. The full Bayesian inferences are compared to the marginal maximum likelihood fit.
"""

# ╔═╡ 827bdaf2-e57b-48ce-af46-c5957c9885b7
using MixedModels

# ╔═╡ 66fc372c-1dec-46ec-8818-8c4998d0daed
begin
	park = CSV.read(bw_datadir("park", "park.csv"), DataFrame)
	item_names = [match(r"^\((\d+),'([^']*)'", l)[2] for l in readlines(bw_datadir("park", "park.txt"))]
	N = nrow(park)
	respondent_ids = sort(unique(park.submission_id))
	J = length(respondent_ids)
	K = length(item_names)
	respondent = indexin(park.submission_id, respondent_ids)
	item = park.question_id
	y = park.answer
	n_responses = [count(==(j), respondent) for j in 1:J]
	data_park = DataFrame(; y, respondent, item, male_name = park.male, white_name = park.white,
		n_responses_full = n_responses[respondent], n_skipped_full = K .- n_responses[respondent])
	(; N, J, K, all_27_answered = round(mean(n_responses .== K); digits = 2), fewest = minimum(n_responses), mean_y = round(mean(y); digits = 2))
end

# ╔═╡ f9b8f55d-7a7f-4ac2-b6dd-4670b08a8a6d
park_data = (; N, J, K, L = 3, y, respondent, item,
	X = Float64.(Matrix(data_park[:, [:male_name, :white_name, :n_skipped_full]])));

# ╔═╡ 6b8d1023-3125-4140-92c5-631c4140823b
function summary_park(fit, names)
	s = fit_summary(fit)
	s = s[in.(s.name, Ref(names)), [:name, :Mean, :StdDev, :R_hat, :ESS_bulk, :ESS_tail]]
	s.Mean = round.(s.Mean; sigdigits = 3); s.StdDev = round.(s.StdDev; sigdigits = 2)
	s.R_hat = round.(s.R_hat; digits = 2); s.ESS_bulk = round.(Int, s.ESS_bulk); s.ESS_tail = round.(Int, s.ESS_tail)
	s
end;

# ╔═╡ da0d9313-ff6b-4fa8-b5c3-80de3ac9080a
md" #### Centered parameterization"

# ╔═╡ d0137ba7-16f4-4d88-aa67-85781939f663
stan_park_3 = "
data {
  int<lower=0> N, J, K, L;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=J> respondent;
  array[N] int<lower=1, upper=K> item;
  matrix[N, L] X;
}
parameters {
  real a;
  vector[L] b;
  real<lower=0> sigma_respondent, sigma_item;
  sum_to_zero_vector[J] a_respondent;
  sum_to_zero_vector[K] a_item;
}
model {
  a_respondent ~ normal(0, sigma_respondent);
  a_item ~ normal(0, sigma_item);
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
";

# ╔═╡ ae425a5a-4802-4c16-8840-b9c777912e48
begin
	t_3 = @elapsed fit_3 = stan(StanModel("park_3", stan_park_3), Sample(; num_warmup = 200, num_samples = 200);
		data = park_data, seed = 1, init = 0.1)
	(seconds = round(t_3), divergent = sum(sampler_diagnostics(fit_3).divergent))
end

# ╔═╡ 7af67cf3-d8d2-4ada-829b-43d9f4f8c369
summary_park(fit_3, ["a", "b[1]", "b[2]", "b[3]", "sigma_respondent", "sigma_item"])

# ╔═╡ 4d0fa3c5-6634-4915-8d61-b334bfa9f9af
md"
Book: sigma_item 2.4 (0.33), ``\hat{R}`` 1.00, bulk ESS 1905.
"

# ╔═╡ 53c34dc2-366a-4c14-85e5-a3ac29e3183d
md" #### Centering predictors"

# ╔═╡ c60efa91-77dc-45be-86ac-dc7bd8b39a2c
stan_park_4 = "
data {
  int<lower=0> N, J, K, L;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=J> respondent;
  array[N] int<lower=1, upper=K> item;
  matrix[N, L] X;
}
transformed data {
  matrix[N, L] X_c;
  for (l in 1:L) {
    X_c[, l] = X[, l] - mean(X[, l]);
  }
}
parameters {
  real a;
  vector[L] b;
  real<lower=0> sigma_respondent, sigma_item;
  sum_to_zero_vector[J] a_respondent;
  sum_to_zero_vector[K] a_item;
}
model {
  a_respondent ~ normal(0, sigma_respondent);
  a_item ~ normal(0, sigma_item);
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X_c, a + a_respondent[respondent] + a_item[item], b);
}
";

# ╔═╡ 54aa0c61-e8d2-4e19-8edd-cfdce91683fe
begin
	t_4 = @elapsed fit_4 = stan(StanModel("park_4", stan_park_4), Sample(; num_warmup = 200, num_samples = 200);
		data = park_data, seed = 1, init = 0.1)
	(seconds = round(t_4), divergent = sum(sampler_diagnostics(fit_4).divergent))
end

# ╔═╡ 6dfa9687-d1c4-497b-901d-06d30cb849af
summary_park(fit_4, ["a", "b[1]", "b[2]", "b[3]", "sigma_respondent", "sigma_item"])

# ╔═╡ 4407a990-20e8-4439-8a25-16080ca6b646
md"
With centered predictors, ``a`` is the intercept for an average case. The final model with the default numbers of iterations (1000 + 1000):
"

# ╔═╡ 8a4e339a-f1e8-4319-8b06-9187f0b2a9e2
begin
	t_final = @elapsed fit_final = stan(StanModel("park_4", stan_park_4), Sample(); data = park_data, seed = 1, init = 0.1)
	post_final = DataFrame(fit_final)
	(seconds = round(t_final), seconds_short = round(t_4), divergent = sum(sampler_diagnostics(fit_final).divergent))
end

# ╔═╡ c05ac595-afed-4a83-a89b-7bbb02640884
summary_park(fit_final, ["a", "b[1]", "b[2]", "b[3]", "sigma_respondent", "sigma_item"])

# ╔═╡ 8d19b326-2778-4875-819d-79a889aff703
md"
Book: with 5 times more iterations the sampling time increases only about 50%, as most time is spent in warmup.
"

# ╔═╡ b109c435-b224-4d28-92ce-37d329fe31b5
md" #### Comparison to lme4"

# ╔═╡ 45aacfe8-1636-4a6e-89b9-66664daf397e
begin
	groups = Dict(:item => Grouping(), :respondent => Grouping())
	t_lme4 = @elapsed fit_lme4 = fit(MixedModel,
		@formula(y ~ 1 + male_name + white_name + n_skipped_full + (1 | item) + (1 | respondent)),
		data_park, Bernoulli(); contrasts = groups, progress = false)
	(seconds = round(t_lme4; digits = 1),)
end

# ╔═╡ 13b97197-087d-4070-a4f9-ccabb36444f1
# conditional modes of the varying intercepts, by level, and (for 29.03) their conditional variances from the
# Laplace approximation: the diagonal of the inverse of Z'WZ + diag(1 / sigma^2)
function ranef_by_level(m, g)
	t = DataFrame(raneftables(m)[g])
	v = zeros(nrow(t)); v[t[:, g]] .= t[:, 2]
	v
end;

# ╔═╡ 5aaec00b-9abc-487c-a6a1-06d3f73732a4
function cond_sd(m)
	mu = fitted(m); w = mu .* (1 .- mu)
	s = VarCorr(m).σρ
	P = zeros(J + K, J + K)
	for i in eachindex(w)
		r, k = respondent[i], J + item[i]
		P[r, r] += w[i]; P[k, k] += w[i]; P[r, k] += w[i]; P[k, r] += w[i]
	end
	for r in 1:J P[r, r] += 1 / s.respondent.σ[1]^2 end
	for k in 1:K P[J + k, J + k] += 1 / s.item.σ[1]^2 end
	v = sqrt.(diag(inv(Symmetric(P))))
	(respondent = v[1:J], item = v[J+1:end])
end;

# ╔═╡ 4ee3c068-99ae-46ad-944d-68737a536a68
sd_lme4 = cond_sd(fit_lme4);

# ╔═╡ 3080c155-86d0-470d-8962-67967169080d
(stan_seconds = round(t_final), lme4_seconds = round(t_lme4; digits = 1), ratio = round(t_final / t_lme4; digits = 1))

# ╔═╡ c3edce4d-2f81-4cbc-9334-2a79224d7ac6
let
	f = Figure(; size = (1000, 450))
	z = quantile(Normal(), 0.95)
	for (i, (g, n)) in enumerate([(:item, K), (:respondent, J)])
		m = ranef_by_level(fit_lme4, g); se = getproperty(sd_lme4, g)
		A = Matrix(post_final[:, ["a_$g.$k" for k in 1:n]])
		q = [quantile(c, [0.05, 0.95]) for c in eachcol(A)]
		ax = Axis(f[1, i]; title = "a_$g", xlabel = "lme4 (MixedModels)", ylabel = "Stan")
		k = i == 1 ? (1:n) : (1:50)
		rangebars!(ax, m[k], first.(q[k]), last.(q[k]); color = (:steelblue, 0.6))
		rangebars!(ax, vec(mean(A; dims = 1))[k], m[k] .- z .* se[k], m[k] .+ z .* se[k]; direction = :x, color = (:red, 0.5))
		scatter!(ax, m[k], vec(mean(A; dims = 1))[k]; color = :black, markersize = 5)
		ablines!(ax, 0, 1; color = :grey, linestyle = :dash)
	end
	f
end

# ╔═╡ fc5d8ea1-c8eb-4dd3-9886-1b7be5076b59
md"
Figure 29.5: point estimates (conditional modes for MixedModels, posterior means for Stan) and 90% intervals (normal approximation, red, horizontal; central posterior intervals, blue, vertical) for (a) the item intercepts and (b) the first 50 respondent intercepts.
"

# ╔═╡ 4efec697-2894-4bc4-a921-ea3d71557301
let
	w(g, n) = vec(mean(mapslices(c -> diff(quantile(c, [0.05, 0.95])), Matrix(post_final[:, ["a_$g.$k" for k in 1:n]]); dims = 1); dims = 2))[1]
	(width_item_stan = round(w("item", K); digits = 2), width_item_lme4 = round(2 * 1.645 * mean(sd_lme4.item); digits = 2),
	 width_respondent_stan = round(w("respondent", J); digits = 2), width_respondent_lme4 = round(2 * 1.645 * mean(sd_lme4.respondent); digits = 2))
end

# ╔═╡ 7d076db5-030f-49fa-a573-6cb7f65a8227
md"
The intervals from Stan are slightly wider on average, as they also average over the uncertainty in sigma_item and sigma_respondent. The Stan item intercepts sum to zero; the conditional modes need not, which shifts the points of panel (a) a little from the diagonal.
"

# ╔═╡ Cell order:
# ╠═58500e26-1181-4522-ad07-b43dfdcc4dd8
# ╠═46ff49bf-c4b0-43bf-a4a3-edc41c480bdf
# ╠═76a766b9-02de-4d81-ae8c-83e76f734022
# ╟─78ca8170-e3d2-4d7d-a1e1-44eb76b0c6f9
# ╟─91c216ee-e2e8-4733-a1e6-605f5dce53a7
# ╠═b6c41d64-d448-45c6-bbcf-9a174092de45
# ╟─5033cbe2-dd95-4d25-a221-7181bb8ce5dc
# ╠═827bdaf2-e57b-48ce-af46-c5957c9885b7
# ╠═66fc372c-1dec-46ec-8818-8c4998d0daed
# ╠═f9b8f55d-7a7f-4ac2-b6dd-4670b08a8a6d
# ╠═6b8d1023-3125-4140-92c5-631c4140823b
# ╟─da0d9313-ff6b-4fa8-b5c3-80de3ac9080a
# ╠═d0137ba7-16f4-4d88-aa67-85781939f663
# ╠═ae425a5a-4802-4c16-8840-b9c777912e48
# ╠═7af67cf3-d8d2-4ada-829b-43d9f4f8c369
# ╟─4d0fa3c5-6634-4915-8d61-b334bfa9f9af
# ╟─53c34dc2-366a-4c14-85e5-a3ac29e3183d
# ╠═c60efa91-77dc-45be-86ac-dc7bd8b39a2c
# ╠═54aa0c61-e8d2-4e19-8edd-cfdce91683fe
# ╠═6dfa9687-d1c4-497b-901d-06d30cb849af
# ╟─4407a990-20e8-4439-8a25-16080ca6b646
# ╠═8a4e339a-f1e8-4319-8b06-9187f0b2a9e2
# ╠═c05ac595-afed-4a83-a89b-7bbb02640884
# ╟─8d19b326-2778-4875-819d-79a889aff703
# ╟─b109c435-b224-4d28-92ce-37d329fe31b5
# ╠═45aacfe8-1636-4a6e-89b9-66664daf397e
# ╠═13b97197-087d-4070-a4f9-ccabb36444f1
# ╠═5aaec00b-9abc-487c-a6a1-06d3f73732a4
# ╠═4ee3c068-99ae-46ad-944d-68737a536a68
# ╠═3080c155-86d0-470d-8962-67967169080d
# ╠═c3edce4d-2f81-4cbc-9334-2a79224d7ac6
# ╟─fc5d8ea1-c8eb-4dd3-9886-1b7be5076b59
# ╠═4efec697-2894-4bc4-a921-ea3d71557301
# ╟─7d076db5-030f-49fa-a573-6cb7f65a8227
