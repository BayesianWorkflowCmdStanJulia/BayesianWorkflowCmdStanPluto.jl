### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 6cb7234e-2171-4e79-b581-1c55c2766192
using Pkg

# ╔═╡ 0a2e980e-90ee-473d-8a1f-4a9aeb75a9de
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ cee20373-d8f8-4fa3-8be5-3871a7d8fbe1
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 3dcbca4b-dd75-4928-b83d-40cb98314afc
md" ## Chapter 29.4 - Sampling problems with latent variables, no vehicles in the park: non-centered parameterizations."

# ╔═╡ 6e134830-3efa-4746-bc7f-f24bb2771465
md" ##### Set page layout for notebook."

# ╔═╡ f12f3a0b-f45d-4cb0-a063-34ff2bebc426
notebook_layout()

# ╔═╡ 357f4e62-f547-4767-8e03-30af767d9b37
md"""
The Bayesian item-response model in Stan, with short runs (200 warmup and 200 sampling iterations): the non-centered parameterization mixes poorly, first because the intercepts are not identified, and with sum-to-zero constraints because the likelihood for each item is strong.
"""

# ╔═╡ f2fb05cb-caa0-4f35-8cd3-bb736c8109ef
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

# ╔═╡ f4e532b4-4a45-4d2b-b347-fab1b98ac10c
park_data = (; N, J, K, L = 3, y, respondent, item,
	X = Float64.(Matrix(data_park[:, [:male_name, :white_name, :n_skipped_full]])));

# ╔═╡ b954174b-3a31-4364-8998-470e1ba05444
function summary_park(fit, names)
	s = fit_summary(fit)
	s = s[in.(s.name, Ref(names)), [:name, :Mean, :StdDev, :R_hat, :ESS_bulk, :ESS_tail]]
	s.Mean = round.(s.Mean; sigdigits = 3); s.StdDev = round.(s.StdDev; sigdigits = 2)
	s.R_hat = round.(s.R_hat; digits = 2); s.ESS_bulk = round.(Int, s.ESS_bulk); s.ESS_tail = round.(Int, s.ESS_tail)
	s
end;

# ╔═╡ ec8e8523-31dd-4213-a578-213dab10f54e
md" #### Non-centered parameterization"

# ╔═╡ d09803d8-51be-4bb4-ba7a-bbf44df71ea4
stan_park_1 = "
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
  vector<multiplier=sigma_respondent>[J] a_respondent;
  vector<multiplier=sigma_item>[K] a_item;
}
model {
  a_respondent ~ normal(0, sigma_respondent);
  a_item ~ normal(0, sigma_item);
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
";

# ╔═╡ cda4bede-4046-4a73-ae05-0f442838f864
begin
	t_1 = @elapsed fit_1 = stan(StanModel("park_1", stan_park_1), Sample(; num_warmup = 200, num_samples = 200);
		data = park_data, seed = 1, init = 0.1)
	post_1 = DataFrame(fit_1)
	(seconds = round(t_1), divergent = sum(sampler_diagnostics(fit_1).divergent), treedepth_hits = sum(sampler_diagnostics(fit_1).treedepth_hits))
end

# ╔═╡ 3e1d9418-bd2d-43f9-bc60-5a4b1d1b41f8
summary_park(fit_1, ["a", "b[1]", "b[2]", "b[3]", "sigma_respondent", "sigma_item", "a_item[1]", "a_item[2]", "a_item[3]", "a_item[4]", "a_respondent[1]", "a_respondent[2]", "a_respondent[3]"])

# ╔═╡ c275508c-a1e6-4f35-afeb-62814a196e68
md"
Book: a -2.8 (0.43), ``\hat{R}`` 1.09, bulk ESS 49; a_item[1] ``\hat{R}`` 1.08, ESS 66; high ESS for the respondent intercepts.
"

# ╔═╡ 31cac5d8-9b82-4dfc-ae0c-5b56ef883785
let
	f = Figure(; size = (1000, 380))
	ax1 = Axis(f[1, 1]; title = "a) trace of a", xlabel = "Iteration", ylabel = "a")
	for c in 1:4
		d = post_1[post_1.chain .== c, :]
		lines!(ax1, d.draw, d.a; label = "chain $c")
	end
	ax2 = Axis(f[1, 2]; title = "b) draws of a and sum(a_item)", xlabel = "a", ylabel = "sum(a_item)")
	scatter!(ax2, post_1.a, vec(sum(Matrix(post_1[:, ["a_item.$k" for k in 1:K]]); dims = 2)); color = (:black, 0.4), markersize = 4)
	f
end

# ╔═╡ 9f56ad0f-ebe3-407e-865f-7a7e294fe72b
md"
Figure 29.3: (a) the high autocorrelation of ``a``, and (b) its strong correlation with the sum of the item intercepts: ``a``, `a_respondent` and `a_item` all shift the total intercept, so they are not well identified separately.
"

# ╔═╡ c7bbedb5-06ba-4671-b698-b5e1da40a71f
md" #### Sum-to-zero constraint"

# ╔═╡ f802b4da-e74a-486d-b493-df59b4b73d9c
stan_park_2 = "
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
  sum_to_zero_vector[J] z_respondent;
  sum_to_zero_vector[K] z_item;
}
transformed parameters {
  vector[J] a_respondent = z_respondent * sigma_respondent;
  vector[K] a_item = z_item * sigma_item;
}
model {
  z_respondent ~ std_normal();
  z_item ~ std_normal();
  b ~ normal(0, 1);
  {sigma_respondent, sigma_item} ~ normal(0, 3);
  y ~ bernoulli_logit_glm(X, a + a_respondent[respondent] + a_item[item], b);
}
";

# ╔═╡ 20273b5f-914e-48ac-b314-fbf5ab7f8320
begin
	t_2 = @elapsed fit_2 = stan(StanModel("park_2", stan_park_2), Sample(; num_warmup = 200, num_samples = 200);
		data = park_data, seed = 1, init = 0.1)
	post_2 = DataFrame(fit_2)
	(seconds = round(t_2), divergent = sum(sampler_diagnostics(fit_2).divergent))
end

# ╔═╡ a4c1181c-e959-46ce-862a-8f9e3deffd74
summary_park(fit_2, ["a", "b[1]", "b[2]", "b[3]", "sigma_respondent", "sigma_item", "z_item[1]", "z_item[2]", "z_item[3]"])

# ╔═╡ 1346372a-00ad-4441-b637-d7345beb5a83
md"
Book: a -2.6 (0.06), ``\hat{R}`` 1.01; sigma_item ``\hat{R}`` 1.14, bulk ESS 28; z_item[1] 3.47 (0.52), ``\hat{R}`` 1.14, ESS 29.
"

# ╔═╡ 06a6a962-8c0d-407f-a4e4-f0dc691c4e14
let
	f = Figure(; size = (1000, 380))
	ax1 = Axis(f[1, 1]; title = "a)", xlabel = "a_item[1]", ylabel = "sigma_item")
	scatter!(ax1, post_2[:, "a_item.1"], post_2.sigma_item; color = (:black, 0.4), markersize = 4)
	ax2 = Axis(f[1, 2]; title = "b)", xlabel = "z_item[1]", ylabel = "log(sigma_item)")
	scatter!(ax2, post_2[:, "z_item.1"], log.(post_2.sigma_item); color = (:black, 0.4), markersize = 4)
	f
end

# ╔═╡ e338042e-ea13-4bb9-bb1a-c49b2586dd1a
md"
Figure 29.4: (a) no sign of a funnel for a_item[1] and sigma_item, but (b) the sampled parameters z_item[1] and log(sigma_item) are strongly correlated: with many observations per item the likelihood is strong, and the centered parameterization is a better choice.
"

# ╔═╡ Cell order:
# ╠═6cb7234e-2171-4e79-b581-1c55c2766192
# ╠═0a2e980e-90ee-473d-8a1f-4a9aeb75a9de
# ╠═cee20373-d8f8-4fa3-8be5-3871a7d8fbe1
# ╟─3dcbca4b-dd75-4928-b83d-40cb98314afc
# ╟─6e134830-3efa-4746-bc7f-f24bb2771465
# ╠═f12f3a0b-f45d-4cb0-a063-34ff2bebc426
# ╟─357f4e62-f547-4767-8e03-30af767d9b37
# ╠═f2fb05cb-caa0-4f35-8cd3-bb736c8109ef
# ╠═f4e532b4-4a45-4d2b-b347-fab1b98ac10c
# ╠═b954174b-3a31-4364-8998-470e1ba05444
# ╟─ec8e8523-31dd-4213-a578-213dab10f54e
# ╠═d09803d8-51be-4bb4-ba7a-bbf44df71ea4
# ╠═cda4bede-4046-4a73-ae05-0f442838f864
# ╠═3e1d9418-bd2d-43f9-bc60-5a4b1d1b41f8
# ╟─c275508c-a1e6-4f35-afeb-62814a196e68
# ╠═31cac5d8-9b82-4dfc-ae0c-5b56ef883785
# ╟─9f56ad0f-ebe3-407e-865f-7a7e294fe72b
# ╟─c7bbedb5-06ba-4671-b698-b5e1da40a71f
# ╠═f802b4da-e74a-486d-b493-df59b4b73d9c
# ╠═20273b5f-914e-48ac-b314-fbf5ab7f8320
# ╠═a4c1181c-e959-46ce-862a-8f9e3deffd74
# ╟─1346372a-00ad-4441-b637-d7345beb5a83
# ╠═06a6a962-8c0d-407f-a4e4-f0dc691c4e14
# ╟─e338042e-ea13-4bb9-bb1a-c49b2586dd1a
