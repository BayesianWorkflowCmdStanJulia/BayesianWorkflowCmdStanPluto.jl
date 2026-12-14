### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 8e2c985f-02ca-4c86-8dbb-9db788b0f38b
using Pkg

# ╔═╡ 97a714e3-1a1d-4dc5-b83b-3c44a595f216
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 7b94c87c-a8d7-4efc-a04a-7108e321c25f
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ f75eec37-c75c-4ac0-8e43-12937d8c4e76
md" ## Chapter 21.3 - Posterior predictive checking, stochastic learning in dogs: further model checking."

# ╔═╡ bed17c41-e33d-4114-b9a5-43048afad1fb
md" ##### Set page layout for notebook."

# ╔═╡ 73e8928c-5839-4c76-8379-825ab52202c1
notebook_layout()

# ╔═╡ def383d4-d6d8-43e5-9155-5492b3355a80
md"""
Section 21.3 of the book: further checks of the two best models, the hierarchical logistic regression (model 0h) and the hierarchical two-parameter logarithmic model (model 4): a test statistic (Figure 21.5), predictions for individual dogs (Figure 21.6), calibration and PAV-adjusted residuals (Figures 21.7, 21.8), prior sensitivity (Figure 21.9) and leave-future-out cross validation.
"""

# ╔═╡ 10db2516-c8be-4d03-b81d-4eb281a48239
begin
	dog_lines = filter(!isempty ∘ strip, readlines(bw_datadir("dogs", "dogs.dat"))[3:end])
	# 30 dogs × 25 trials, 1 = shock, 0 = avoidance
	shock = reduce(vcat, [permutedims(Int.(split(l)[2:26] .== "S")) for l in dog_lines])
	J, T = size(shock)
	dogs_data = (J = J, T = T, y = shock, T_obs = T)
	(dogs = J, trials = T, shocks = sum(shock))
end

# ╔═╡ f978d6ca-2356-4fcb-9d00-d58a2667c8e3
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

# ╔═╡ 18c33dda-a256-4db9-9d69-20f0bf5dc652
begin
	# isotonic regression by pool-adjacent-violators, for y sorted by the predictions
	function pav(y)
		v, wt = Float64[], Int[]
		for yi in y
			push!(v, yi); push!(wt, 1)
			while length(v) > 1 && v[end - 1] > v[end]
				w = wt[end - 1] + wt[end]
				v[end - 1] = (v[end - 1] * wt[end - 1] + v[end] * wt[end]) / w
				wt[end - 1] = w
				pop!(v); pop!(wt)
			end
		end
		reduce(vcat, fill.(v, wt))
	end
	# CORP reliability diagram (Dimitriadis, Gneiting and Jordan 2021): the PAV-recalibrated
	# probabilities (red) and a 90% consistency band from resampling under calibration (blue)
	function reliability_diagram!(ax, p, y; nsim = 1000, rng = Xoshiro(1))
		o = sortperm(p)
		ps, ys = p[o], y[o]
		cal = pav(ys)
		sims = reduce(hcat, [pav(rand(rng, length(ps)) .< ps) for _ in 1:nsim])
		band!(ax, ps, [quantile(r, 0.05) for r in eachrow(sims)], [quantile(r, 0.95) for r in eachrow(sims)]; color = (:steelblue, 0.4))
		lines!(ax, [0, 1], [0, 1]; color = :grey)
		stairs!(ax, ps, cal; color = :red, step = :post)
		hist!(ax, ps; bins = 0:0.02:1, normalization = :probability, scale_to = 0.15, offset = -0.2, color = :grey)
		limits!(ax, -0.02, 1.02, -0.22, 1.02)
		ax
	end
	# LOO predictive probability of y > th
	loo_prob(post, w, th, n) = min.(vec(sum(w .* (draws_of(post, "y_rep", n) .> th); dims = 1)), 1)
end;

# ╔═╡ 3ccac584-9660-423d-9a78-cdacb04d699e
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

# ╔═╡ 3d96dfd5-a133-4cbb-91c8-da7dce8b5988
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

# ╔═╡ 61eaa2f8-5224-47c0-9036-426ffe09281a
begin
	post_m0h = posterior_df(stan(StanModel("dogs_m0h", stan_dogs_m0h), Sample(); data = dogs_data, seed = 1234))
	post_m4 = posterior_df(stan(StanModel("dogs_m4", stan_dogs_m4), Sample(); data = dogs_data, seed = 1234))
end;

# ╔═╡ 446f1c6b-8541-4f49-a2b3-b0e8f30047aa
md" #### Figure 21.5: posterior predictive check with the mean number of switches between shocks and avoidances."

# ╔═╡ ec686bed-031d-47f0-912f-336bf0676894
begin
	mean_switches(y) = mean(sum(abs.(diff(y; dims = 2)); dims = 2))
	let f = Figure(; size = (1000, 330))
		for (c, (label, post)) in enumerate([("Model 0h: hier. logit", post_m0h), ("Model 4: hier. log", post_m4)])
			Y = yrep_array(post, J, T)
			ax = Axis(f[1, c]; title = label, xlabel = "mean number of switches")
			hideydecorations!(ax)
			hist!(ax, [mean_switches(Y[s, :, :]) for s in 1:size(Y, 1)]; bins = 30, color = :lightblue, label = "T(yrep)")
			vlines!(ax, mean_switches(shock); color = :darkblue, linewidth = 3, label = "T(y)")
			axislegend(ax)
		end
		f
	end
end

# ╔═╡ 69d3d827-a041-48ca-aa49-8c4e0b0be8a4
md"
Neither model shows more structure in time than the data have.

#### Figure 21.6: shock probabilities for the first 9 dogs (median and 95% interval), with the data.
"

# ╔═╡ 6271a687-447d-4ea1-acc7-1abed4eeac8b
let
	f = Figure(; size = (1000, 800))
	for (c, (label, post, color)) in enumerate([("Model 0h", post_m0h, :steelblue), ("Model 4", post_m4, :darkorange)])
		for j in 1:9
			ax = Axis(f[(j - 1) ÷ 3 + 1, (j - 1) % 3 + 1]; title = "dog $j", yticks = [0, 1])
			P = Matrix(post[:, ["p.$j.$t" for t in 1:T]])
			band!(ax, 1:T, [quantile(c, 0.025) for c in eachcol(P)], [quantile(c, 0.975) for c in eachcol(P)]; color = (color, 0.3))
			lines!(ax, 1:T, vec(median(P; dims = 1)); color, label = label)
			c == 2 && scatter!(ax, 1:T, shock[j, :]; color = :black, markersize = 5)
			j == 1 && c == 2 && axislegend(ax; position = :rt, labelsize = 10)
		end
	end
	f
end

# ╔═╡ 23680cb9-7b17-49b0-8222-5e3f40ec0e5f
md"
The biggest difference is at trial 2, and the logarithmic model has a bigger drop after the first avoidance; the differences are small.

#### Figure 21.7: PAV-adjusted calibration of the LOO predictive probabilities of a shock.
"

# ╔═╡ f425199a-31b7-480c-b80b-1b1c4efa3002
begin
	y_obs = vec(shock[:, 2:T])             # dog fastest, trials 2..T, as obs_names
	time_obs = repeat(2:T; inner = J)
	loo_epred(post) = vec(sum(psis_weights(loglik_matrix(post, J, T))[1] .* p_matrix(post, J, T); dims = 1))
	epred_0h, epred_4 = loo_epred(post_m0h), loo_epred(post_m4)
	let f = Figure(; size = (1000, 480))
		for (c, (label, e)) in enumerate([("Model 0h", epred_0h), ("Model 4", epred_4)])
			reliability_diagram!(Axis(f[1, c]; title = label, xlabel = "Predicted (LOO)", ylabel = "Conditional event probabilities", aspect = 1), e, y_obs .== 1)
		end
		f
	end
end

# ╔═╡ 25075d09-0fb2-4026-b71c-a59bb31f9b4c
md"
Both are well calibrated; no difference appears.

#### Figure 21.8: PAV-adjusted residuals against time.

The PAV-recalibrated probabilities minus the predicted probabilities, with a 90% band from resampling the outcomes under the predicted probabilities (smoothed over time), as in the `ppc_pava_residual` function of `dogs.R`.
"

# ╔═╡ 40be283a-dbfb-4507-9392-0f1f3ff089bb
function pava_residual!(ax, y, epred, x; nsim = 1000, prob = 0.9, bw = 1.0, rng = Xoshiro(1))
	o = sortperm(epred)
	cep = similar(epred); cep[o] = pav(y[o])
	sims = reduce(hcat, [let c = similar(epred); c[o] = pav(rand(rng, length(o)) .< epred[o]); c end for _ in 1:nsim])
	lo = [quantile(r, (1 - prob) / 2) for r in eachrow(sims)] .- epred
	hi = [quantile(r, (1 + prob) / 2) for r in eachrow(sims)] .- epred
	# smooth the band over x with a Gaussian kernel
	xs = sort(unique(x))
	K = [pdf(Normal(xi, bw), xj) for xi in xs, xj in x]
	K ./= sum(K; dims = 2)
	band!(ax, xs, K * lo, K * hi; color = (:steelblue, 0.25))
	hlines!(ax, 0; color = (:black, 0.3))
	inside = lo .<= cep .- epred .<= hi
	scatter!(ax, x .+ 0.3 .* (rand(rng, length(x)) .- 0.5), cep .- epred; color = ifelse.(inside, :steelblue, :red), markersize = 4)
	ax
end;

# ╔═╡ 1ab5e172-6a9b-4585-89df-d99862f44429
let f = Figure(; size = (1000, 380))
	for (c, (label, e)) in enumerate([("Model 0h: hier. logit", epred_0h), ("Model 4: hier. log", epred_4)])
		pava_residual!(Axis(f[1, c]; title = label, xlabel = "Time", ylabel = "PAVA residual"), y_obs, e, Float64.(time_obs))
	end
	f
end

# ╔═╡ c3ca6fe0-ae2a-4106-b28e-652a05e6bcf7
md"
No big difference in the residuals between the two models.

#### Figure 21.9: power-scaling prior and likelihood sensitivity.

The change of the posterior mean between ``\alpha = 0.8`` and 1.25 in posterior sds (a simpler measure than `priorsense`'s CJS gradient, see notebook 08.05).
"

# ╔═╡ 592c45d0-e53e-4bd2-8796-54ebb256a63d
let
	function ps_table(post, vars, label)
		ll = vec(sum(loglik_matrix(post, J, T); dims = 2))
		shift(x, lr) = (sum(importance_weights(0.25 .* lr)[1] .* x) - sum(importance_weights(-0.2 .* lr)[1] .* x)) / std(x)
		DataFrame([(model = label, variable = v, prior = round(shift(post[:, v], post.lprior); digits = 3),
			likelihood = round(shift(post[:, v], ll); digits = 3)) for v in vars])
	end
	vcat(ps_table(post_m0h, ["Intercept", "beta", "sd_dog.1", "sd_dog.2", "cor_dog"], "Model 0h"),
		ps_table(post_m4, ["mu_logit_ab.1", "mu_logit_ab.2", "sigma_logit_ab.1", "sigma_logit_ab.2", "rho_logit_ab"], "Model 4"))
end

# ╔═╡ 68bd224b-65fa-452b-a310-1a5e2a161e1c
md"
The prior sensitivity is small for all parameters and smaller than the likelihood sensitivity: the data are informative and the posterior is not sensitive to the particular weak priors.

### Leave-future-out cross validation

The data are sequential, so we also predict each trial ``t = 5, \dots, 25`` for all dogs from fits to the trials before it (21 fits per model, as in `dogs.R`). The pointwise values are the log predictive densities of the 30 dogs' outcomes at each trial.
"

# ╔═╡ 77dd38da-c29d-4631-9de8-c124afe7942f
begin
	function lfo(model)
		asyncmap(5:T; ntasks = 4) do t
			post = posterior_df(stan(model, Sample(); data = merge(dogs_data, (T_obs = t - 1,)), seed = 1234))
			ll = vec(sum(Matrix(post[:, ["log_lik.$j.$(t - 1)" for j in 1:J]]); dims = 2))
			maximum(ll) + log(mean(exp.(ll .- maximum(ll))))
		end
	end
	t_lfo = @elapsed begin
		lfo_0h = lfo(StanModel("dogs_m0h", stan_dogs_m0h))
		lfo_4 = lfo(StanModel("dogs_m4", stan_dogs_m4))
	end
	(seconds = round(t_lfo), comparison = loo_compare(["bfit_4" => lfo_4, "bfit_0h" => lfo_0h]))
end

# ╔═╡ 1096ef1b-e67c-40bd-8247-58874e5d8023
md"
The book: bfit_0h ``-2.2`` (se 3.4) relative to bfit_4; here about ``-0.6`` (se 3.5). There is no practical difference in predicting the future either.
"

# ╔═╡ Cell order:
# ╠═8e2c985f-02ca-4c86-8dbb-9db788b0f38b
# ╠═97a714e3-1a1d-4dc5-b83b-3c44a595f216
# ╠═7b94c87c-a8d7-4efc-a04a-7108e321c25f
# ╟─f75eec37-c75c-4ac0-8e43-12937d8c4e76
# ╟─bed17c41-e33d-4114-b9a5-43048afad1fb
# ╠═73e8928c-5839-4c76-8379-825ab52202c1
# ╟─def383d4-d6d8-43e5-9155-5492b3355a80
# ╠═10db2516-c8be-4d03-b81d-4eb281a48239
# ╠═f978d6ca-2356-4fcb-9d00-d58a2667c8e3
# ╠═18c33dda-a256-4db9-9d69-20f0bf5dc652
# ╠═3ccac584-9660-423d-9a78-cdacb04d699e
# ╠═3d96dfd5-a133-4cbb-91c8-da7dce8b5988
# ╠═61eaa2f8-5224-47c0-9036-426ffe09281a
# ╟─446f1c6b-8541-4f49-a2b3-b0e8f30047aa
# ╠═ec686bed-031d-47f0-912f-336bf0676894
# ╟─69d3d827-a041-48ca-aa49-8c4e0b0be8a4
# ╠═6271a687-447d-4ea1-acc7-1abed4eeac8b
# ╟─23680cb9-7b17-49b0-8222-5e3f40ec0e5f
# ╠═f425199a-31b7-480c-b80b-1b1c4efa3002
# ╟─25075d09-0fb2-4026-b71c-a59bb31f9b4c
# ╠═40be283a-dbfb-4507-9392-0f1f3ff089bb
# ╠═1ab5e172-6a9b-4585-89df-d99862f44429
# ╟─c3ca6fe0-ae2a-4106-b28e-652a05e6bcf7
# ╠═592c45d0-e53e-4bd2-8796-54ebb256a63d
# ╟─68bd224b-65fa-452b-a310-1a5e2a161e1c
# ╠═77dd38da-c29d-4631-9de8-c124afe7942f
# ╟─1096ef1b-e67c-40bd-8247-58874e5d8023
