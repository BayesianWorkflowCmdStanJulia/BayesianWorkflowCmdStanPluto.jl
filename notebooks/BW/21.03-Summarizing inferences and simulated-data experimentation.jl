### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 6bd636c8-4cf5-4e9e-a76b-41b4f96de38d
using Pkg

# ╔═╡ d26b3461-17ae-4e33-8685-54a4e19cb9a6
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 4f46e72f-2826-42b8-8a3f-69508ee89ee5
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 374f9af7-02f2-4030-af12-d3b866f86f2a
md" ## Chapter 21.4-21.5 - Posterior predictive checking, stochastic learning in dogs: summarizing inferences and simulated-data experimentation."

# ╔═╡ a41b3a0d-77a9-44a1-a7be-237441342050
md" ##### Set page layout for notebook."

# ╔═╡ 16e2df23-34d8-4238-a99c-c65f8fadc406
notebook_layout()

# ╔═╡ 815b70a2-9bfe-4f66-9ae4-e4360421e416
md"""
Sections 21.4 and 21.5 of the book: posterior simulations of the dog parameters of the hierarchical logarithmic model (Figures 21.10, 21.11), the model fitted to data simulated from the hierarchical logistic regression (Figure 21.12), and fits to simulated data with 30 dogs and 25 trials, 50 trials, and 300 dogs (Figures 21.13, 21.14).
"""

# ╔═╡ 16120c83-36c8-46cb-8d13-774eb91f26bd
begin
	dog_lines = filter(!isempty ∘ strip, readlines(bw_datadir("dogs", "dogs.dat"))[3:end])
	# 30 dogs × 25 trials, 1 = shock, 0 = avoidance
	shock = reduce(vcat, [permutedims(Int.(split(l)[2:26] .== "S")) for l in dog_lines])
	J, T = size(shock)
	dogs_data = (J = J, T = T, y = shock, T_obs = T)
	(dogs = J, trials = T, shocks = sum(shock))
end

# ╔═╡ a2145ab5-98a7-472e-9a82-3b3fa6c0fdc4
begin
	# y_rep draws as an array draws × dogs × trials
	function yrep_array(post, J, T)
		Y = Array{Int}(undef, nrow(post), J, T)
		for j in 1:J, t in 1:T
			Y[:, j, t] = post[:, "y_rep.$j.$t"]
		end
		Y
	end
	# draws × observations matrices, observations (dog, trial) for trials 2..T, dog fastest
	obs_names(name, J, T; shift = 0) = ["$name.$j.$(t - shift)" for t in 2:T for j in 1:J]
	loglik_matrix(post, J, T) = Matrix(post[:, obs_names("log_lik", J, T; shift = 1)])
	p_matrix(post, J, T) = Matrix(post[:, obs_names("p", J, T)])
	# a heat map of shocks (dark) and avoidances, dogs ordered by the trial of their last shock
	function plot_dogs!(ax, y)
		last_shock = [findlast(==(1), y[j, :]) for j in axes(y, 1)]
		yo = y[sortperm(last_shock), :]
		heatmap!(ax, 1:size(yo, 2), 1:size(yo, 1), permutedims(yo); colormap = [:lightyellow, :darkred])
		hidedecorations!(ax)
		ax
	end
end;

# ╔═╡ a58096b1-6084-43b4-b0f3-eb7afcc63f8c
stan_dogs_m0h = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  real Intercept;
  real beta;
  vector<lower=0>[2] sd_dog;
  cholesky_factor_corr[2] L;
  matrix[2, J] z;
}
transformed parameters {
  matrix[J, 2] r = (diag_pre_multiply(sd_dog, L) * z)';
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = inv_logit(Intercept + r[j, 1] + (beta + r[j, 2]) * (t - tbar));
  real lprior = student_t_lpdf(Intercept | 3, 0, 2.5) + normal_lpdf(beta | 0, 1)
                + student_t_lpdf(sd_dog | 3, 0, 2.5) + lkj_corr_cholesky_lpdf(L | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real cor_dog = L[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      y_rep[j, t] = bernoulli_rng(p[j, t]);
    }
  }
}
";

# ╔═╡ 6a7156df-27fa-427f-9886-5e71ac0e7b58
stan_dogs_m4 = "
data {
  int<lower=1> J;
  int<lower=2> T;
  array[J, T] int<lower=0, upper=1> y;   // 1 = shock; trial 1 is always a shock
  int<lower=1, upper=T> T_obs;            // trials 2..T_obs are in the likelihood
}
transformed data {
  matrix[J, T] prev_shock;                // shocks before trial t
  matrix[J, T] prev_avoid;                // avoidances before trial t
  for (j in 1:J) {
    prev_shock[j, 1] = 0;
    prev_avoid[j, 1] = 0;
    for (t in 2:T) {
      prev_shock[j, t] = prev_shock[j, t - 1] + y[j, t - 1];
      prev_avoid[j, t] = prev_avoid[j, t - 1] + 1 - y[j, t - 1];
    }
  }
  real tbar = 13.5;                       // mean of trials 2..25, to center time as brms does
}
parameters {
  vector[2] mu_logit_ab;
  vector<lower=0>[2] sigma_logit_ab;
  cholesky_factor_corr[2] L_logit_ab;
  matrix[J, 2] z;
}
transformed parameters {
  matrix[J, 2] logit_ab = rep_vector(1, J) * mu_logit_ab' + z * diag_pre_multiply(sigma_logit_ab, L_logit_ab)';
  vector[J] a = inv_logit(logit_ab[, 1]);
  vector[J] b = inv_logit(logit_ab[, 2]);
  matrix[J, T] p;
  for (j in 1:J) for (t in 1:T) p[j, t] = a[j]^prev_shock[j, t] * b[j]^prev_avoid[j, t];
  real lprior = student_t_lpdf(mu_logit_ab | 3, 0, 2.5) + student_t_lpdf(sigma_logit_ab | 3, 0, 2.5)
                + lkj_corr_cholesky_lpdf(L_logit_ab | 1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  for (j in 1:J) y[j, 2:T_obs] ~ bernoulli(p[j, 2:T_obs]);
}
generated quantities {
  real rho_logit_ab = L_logit_ab[2, 1];
  matrix[J, T - 1] log_lik;
  array[J, T] int y_rep;
  for (j in 1:J) {
    real ps = 0;
    real pa = 0;
    y_rep[j, 1] = 1;
    for (t in 2:T) {
      log_lik[j, t - 1] = bernoulli_lpmf(y[j, t] | p[j, t]);
      ps += y_rep[j, t - 1];
      pa += 1 - y_rep[j, t - 1];
      y_rep[j, t] = bernoulli_rng(a[j]^ps * b[j]^pa);
    }
  }
}
";

# ╔═╡ 03839d57-5929-4e15-aa93-792661f19a70
begin
	m_0h = StanModel("dogs_m0h", stan_dogs_m0h)
	m_4 = StanModel("dogs_m4", stan_dogs_m4)
	post_m0h = posterior_df(stan(m_0h, Sample(); data = dogs_data, seed = 1234))
	post_m4 = posterior_df(stan(m_4, Sample(); data = dogs_data, seed = 1234))
end;

# ╔═╡ 5c455210-e233-46b8-ac4e-82819c07cd6f
md" #### Figure 21.10: 10 posterior simulations of the parameters ``(a_j, b_j)`` of the 30 dogs."

# ╔═╡ 960df46e-9193-464f-a978-7c34e596422f
let
	f = Figure(; size = (1100, 480))
	Label(f[0, 1:5], "10 posterior simulations of the parameters of the 30 dogs")
	for (k, s) in enumerate(round.(Int, range(1, nrow(post_m4); length = 10)))
		ax = Axis(f[(k - 1) ÷ 5 + 1, (k - 1) % 5 + 1]; xlabel = "a", ylabel = "b", aspect = 1)
		lines!(ax, [0.55, 1], [0.55, 1]; color = :grey, linewidth = 0.5)
		scatter!(ax, [post_m4[s, "a.$j"] for j in 1:J], [post_m4[s, "b.$j"] for j in 1:J]; color = :black, markersize = 4)
		limits!(ax, 0.55, 1, 0.55, 1)
	end
	f
end

# ╔═╡ fe6dace8-2310-4a49-ad33-5ac6a1d0e203
md"
The ten graphs look quite different: the hyperparameters are uncertain. The data are consistent with little variation among dogs, or with variation in only one of the two parameters, or in both. For most dogs ``b_j < a_j``: dogs learn more from avoidances than from shocks.

#### Figure 21.11: posterior medians of ``(a_j, b_j)``; it would be a mistake to take these point estimates too seriously.
"

# ╔═╡ 1a636c8e-4c05-402c-abd8-179db27baf2f
let
	f = Figure(; size = (450, 450))
	ax = Axis(f[1, 1]; xlabel = "â", ylabel = "b̂", title = "Posterior medians from fitted model", aspect = 1)
	lines!(ax, [0.55, 1], [0.55, 1]; color = :grey, linewidth = 0.5)
	scatter!(ax, [median(post_m4[:, "a.$j"]) for j in 1:J], [median(post_m4[:, "b.$j"]) for j in 1:J]; color = :black, markersize = 6)
	limits!(ax, 0.55, 1, 0.55, 1)
	f
end

# ╔═╡ 4c3e7904-e352-4faa-bd20-56d9deedb34a
md"
### Fitting the model to data simulated from another model

Does ``a \neq b`` mean that dogs learn different amounts from shocks and avoidances? Simulate one dataset from the hierarchical logistic regression (model 0h), which has only one parameter for the change over time per dog, and fit model 4 to it.

#### Figure 21.12: posterior of the population values ``a = \text{logit}^{-1}(\mu_{\text{logit}(a)})`` and ``b = \text{logit}^{-1}(\mu_{\text{logit}(b)})``, model 4 fitted to the real data and to data simulated from model 0h.
"

# ╔═╡ df018fa5-680a-49c0-b096-7fd97478a60c
begin
	y_sim0h = yrep_array(post_m0h, J, T)[1, :, :]
	post_m4_sim = posterior_df(stan(m_4, Sample(); data = merge(dogs_data, (y = y_sim0h,)), seed = 1234))
	let f = Figure(; size = (700, 500))
		for (r, (label, post)) in enumerate([("Model 4: hier. log, fitted to the original data", post_m4),
				("Model 4: hier. log, fitted to Model 0h simulation", post_m4_sim)])
			ax = Axis(f[r, 1]; title = label, yticks = ([1, 2], ["a", "b"]))
			for (k, v) in enumerate(["mu_logit_ab.1", "mu_logit_ab.2"])
				x = logistic.(post[:, v])
				d = kde(x)
				band!(ax, d.x, fill(k, length(d.x)), k .+ 0.8 .* d.density ./ maximum(d.density); color = (:steelblue, 0.6))
			end
			xlims!(ax, 0.65, 0.97)
		end
		f
	end
end

# ╔═╡ 58f06a4a-5dd7-4892-81e9-78b24d98142d
md"
There is no practical difference: the data simulated from the logistic model also give ``b < a``. Time correlates highly with both the number of previous shocks and the number of previous avoidances, so this difference cannot be read as evidence of different learning from shocks and avoidances.

### Fitting the model to data simulated from the same model

Hyperparameters close to the posterior medians of model 4: ``\mu_{\text{logit}(ab)} = (2.4, 1.3)``, ``\sigma_{\text{logit}(ab)} = (0.32, 0.40)``, and correlation 0 (it does not seem reasonable that dogs that learn more from shocks learn less from avoidances).
"

# ╔═╡ 36415665-5b03-4531-93a6-575749296cfc
begin
	function simulate_dogs(a, b, T; rng)
		y = zeros(Int, length(a), T)
		for j in eachindex(a)
			ps, pa = 0, 0
			y[j, 1] = 1
			for t in 2:T
				ps += y[j, t - 1]
				pa += 1 - y[j, t - 1]
				y[j, t] = rand(rng) < a[j]^ps * b[j]^pa
			end
		end
		y
	end
	rng = Xoshiro(123)
	sim_ab(n) = (logistic.(2.4 .+ 0.32 .* randn(rng, n)), logistic.(1.3 .+ 0.40 .* randn(rng, n)))
	a_true, b_true = sim_ab(30)
	y_new = simulate_dogs(a_true, b_true, 25; rng)
	post_new = posterior_df(stan(m_4, Sample(); data = (J = 30, T = 25, y = y_new, T_obs = 25), seed = 1234))
end;

# ╔═╡ d7be7810-5ad6-4a73-b5bb-9d72054799dd
function calibration_check!(ax, post, a, b)
	lines!(ax, [0.55, 1], [0.55, 1]; color = :grey, linewidth = 0.5)
	for (v, truth, color) in [("a", a, :blue), ("b", b, :red)]
		for j in eachindex(truth)
			x = post[:, "$v.$j"]
			lines!(ax, [quantile(x, 0.25), quantile(x, 0.75)], [truth[j], truth[j]]; color, linewidth = 0.7)
		end
		scatter!(ax, [median(post[:, "$v.$j"]) for j in eachindex(truth)], truth; color, markersize = 5)
	end
	limits!(ax, 0.55, 1, 0.55, 1)
	ax
end;

# ╔═╡ a1bd09ee-ed70-4969-b7bd-702c5271cb22
md" #### Figure 21.13: (a) simulated parameters, (b) simulated data, (c) true values against posterior medians and 50% intervals (blue ``a_j``, red ``b_j``)."

# ╔═╡ 98fbfd35-aabb-4621-aa4b-8e4e5f41543e
let f = Figure(; size = (1100, 400))
	ax = Axis(f[1, 1]; xlabel = "a", ylabel = "b", title = "Simulated parameters", aspect = 1)
	lines!(ax, [0.55, 1], [0.55, 1]; color = :grey, linewidth = 0.5)
	scatter!(ax, a_true, b_true; color = :black, markersize = 5)
	limits!(ax, 0.55, 1, 0.55, 1)
	plot_dogs!(Axis(f[1, 2]; title = "Simulated data"), y_new)
	calibration_check!(Axis(f[1, 3]; xlabel = "Posterior inference", ylabel = "True parameter value",
		title = "Calibration check of posterior intervals", aspect = 1), post_new, a_true, b_true)
	f
end

# ╔═╡ 9b73804e-70fb-47e2-a5fc-c67320277b46
(coverage_50_a = mean([quantile(post_new[:, "a.$j"], 0.25) <= a_true[j] <= quantile(post_new[:, "a.$j"], 0.75) for j in 1:30]),
 coverage_50_b = mean([quantile(post_new[:, "b.$j"], 0.25) <= b_true[j] <= quantile(post_new[:, "b.$j"], 0.75) for j in 1:30]))

# ╔═╡ df62e6aa-86e0-45e4-b6b4-36a5e9493931
md"
The estimates are close to the true values, but the posterior medians are pooled strongly: 25 trials are not enough to tell the dogs apart. The book finds about half of the 50% intervals containing the true values; in this simulation it is a third for both ``a`` and ``b``. With one dataset of 30 dogs, whose parameters are also correlated through the shared hyperparameters, the coverage of a single check varies a lot; to really check the fitting procedure the simulation would have to be repeated many times (as in Chapter 14).

#### Figure 21.14: the same dogs with 50 trials.
"

# ╔═╡ 0cd7bb54-b3a3-42d6-9550-3ffcedd40fc7
begin
	y_50 = simulate_dogs(a_true, b_true, 50; rng)
	post_50 = posterior_df(stan(m_4, Sample(); data = (J = 30, T = 50, y = y_50, T_obs = 50), seed = 1234))
	let f = Figure(; size = (800, 400))
		plot_dogs!(Axis(f[1, 1]; title = "Simulated data: 50 trials"), y_50)
		calibration_check!(Axis(f[1, 2]; xlabel = "Posterior inference", ylabel = "True parameter value",
			title = "Calibration check based on 50 trials", aspect = 1), post_50, a_true, b_true)
		f
	end
end

# ╔═╡ 73f66c1e-d4d8-49b8-99a1-b99d5ccf4365
md"
No better: trials 26-50 are almost all avoidances and carry essentially no information, so there is an inherent limit to what can be learned about each dog.

### 300 dogs
"

# ╔═╡ 468fc3cd-929d-4955-ba8e-6c617b18a57f
begin
	a_300, b_300 = sim_ab(300)
	y_300 = simulate_dogs(a_300, b_300, 25; rng)
	res_300 = stan(m_4, Sample(); data = (J = 300, T = 25, y = y_300, T_obs = 25), seed = 1234)
	post_300 = posterior_df(res_300)
	(true_a12 = round.(a_300[1:2]; digits = 2), true_b12 = round.(b_300[1:2]; digits = 2),
	 summary = DataFrame([(variable = v, mean = mean(post_300[:, v]), sd = std(post_300[:, v]), q05 = quantile(post_300[:, v], 0.05), q95 = quantile(post_300[:, v], 0.95))
		for v in ["mu_logit_ab.1", "mu_logit_ab.2", "sigma_logit_ab.1", "sigma_logit_ab.2", "rho_logit_ab", "a.1", "a.2", "b.1", "b.2"]]))
end

# ╔═╡ 652b078f-a158-4fed-aea9-84adede8873f
md"
The book (for its simulation): ``\mu = (2.40, 1.28)`` with sd 0.06 and 0.05, ``\sigma = (0.30, 0.40)``, and a correlation of ``-0.02`` with 90% interval ``(-0.39, 0.45)``. With 300 dogs the population means and scales are estimated precisely (here the 90% interval of ``\mu_{\text{logit}(b)}`` just misses the true 1.3), the individual dogs are not, and even 300 dogs are not enough to identify the correlation (true value 0).
"

# ╔═╡ Cell order:
# ╠═6bd636c8-4cf5-4e9e-a76b-41b4f96de38d
# ╠═d26b3461-17ae-4e33-8685-54a4e19cb9a6
# ╠═4f46e72f-2826-42b8-8a3f-69508ee89ee5
# ╟─374f9af7-02f2-4030-af12-d3b866f86f2a
# ╟─a41b3a0d-77a9-44a1-a7be-237441342050
# ╠═16e2df23-34d8-4238-a99c-c65f8fadc406
# ╟─815b70a2-9bfe-4f66-9ae4-e4360421e416
# ╠═16120c83-36c8-46cb-8d13-774eb91f26bd
# ╠═a2145ab5-98a7-472e-9a82-3b3fa6c0fdc4
# ╠═a58096b1-6084-43b4-b0f3-eb7afcc63f8c
# ╠═6a7156df-27fa-427f-9886-5e71ac0e7b58
# ╠═03839d57-5929-4e15-aa93-792661f19a70
# ╟─5c455210-e233-46b8-ac4e-82819c07cd6f
# ╠═960df46e-9193-464f-a978-7c34e596422f
# ╟─fe6dace8-2310-4a49-ad33-5ac6a1d0e203
# ╠═1a636c8e-4c05-402c-abd8-179db27baf2f
# ╟─4c3e7904-e352-4faa-bd20-56d9deedb34a
# ╠═df018fa5-680a-49c0-b096-7fd97478a60c
# ╟─58f06a4a-5dd7-4892-81e9-78b24d98142d
# ╠═36415665-5b03-4531-93a6-575749296cfc
# ╠═d7be7810-5ad6-4a73-b5bb-9d72054799dd
# ╟─a1bd09ee-ed70-4969-b7bd-702c5271cb22
# ╠═98fbfd35-aabb-4621-aa4b-8e4e5f41543e
# ╠═9b73804e-70fb-47e2-a5fc-c67320277b46
# ╟─df62e6aa-86e0-45e4-b6b4-36a5e9493931
# ╠═0cd7bb54-b3a3-42d6-9550-3ffcedd40fc7
# ╟─73f66c1e-d4d8-49b8-99a1-b99d5ccf4365
# ╠═468fc3cd-929d-4955-ba8e-6c617b18a57f
# ╟─652b078f-a158-4fed-aea9-84adede8873f
