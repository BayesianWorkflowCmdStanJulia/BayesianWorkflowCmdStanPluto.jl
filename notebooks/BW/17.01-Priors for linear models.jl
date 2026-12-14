### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ b25ed5cf-976e-4853-a591-062ca1661e02
using Pkg

# ╔═╡ f1d3f1c3-b9e2-4466-a3ac-de582675cb74
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ e004d094-e847-4776-aa65-cc03a3551fd1
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 711260ef-cfe0-446c-9964-8a9fc4a5f767
md" ## Chapter 17.1 - Prior specification for regression models, a sleep study: priors for linear models."

# ╔═╡ abc59613-b297-449f-8b3f-216d4e53777b
md" ##### Set page layout for notebook."

# ╔═╡ dd3b2e6b-74ad-48e0-afe3-aa4669188185
notebook_layout()

# ╔═╡ e244e492-31bc-4a50-a70f-e4e574f8be1e
md"""
Section 17.1 of the book (`sleep_study/sleep_study.R`): reaction times of 18 people under sleep deprivation, a linear regression on the number of days with weakly informative priors, a prior predictive check, and prior sensitivity analysis for a weak, a narrow normal and a narrow ``t_7`` prior on the slope. The book uses `brms` and `priorsense`; here one Stan program and `importance_weights` do the same.
"""

# ╔═╡ ec54478f-1926-4e48-9d44-acf569bb2b9c
begin
	sleep = CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame)
	# days 0-1 were adaptation and training, day 2 the baseline: drop days 0-1, day 2 becomes day 0
	sleep = filter(:days => >=(2), sleep)
	sleep.days .-= 2
	subjects = unique(sleep.subj)
	sleep.j = indexin(sleep.subj, subjects)
	(N = nrow(sleep), people = length(subjects), days = extrema(sleep.days))
end

# ╔═╡ 1661e9a1-c998-42c3-ab89-9057090d98a5
md"
All models of the chapter are fitted with one Stan program, which plays the role of the `brms` formulas of the book: a normal, lognormal or Student ``t`` data model (`family`), no varying effects, varying intercepts, or varying intercepts and slopes per person (`K`), and the prior parameters as data. As in `brms`, the predictor is centered, `Intercept` is the intercept at the mean number of days, and `b0` the intercept at day 0. The log prior density `lprior` and the pointwise log likelihood `log_lik` are saved for power-scaling sensitivity analysis and cross validation; `w` can leave observations out of the likelihood.
"

# ╔═╡ 055ea586-8155-4a1e-bd72-bc7ccc97945c
stan_sleep = "
functions {
  // pointwise log likelihood: 1 normal, 2 lognormal, 3 Student t
  vector pointwise_ll(vector y, vector mu, real sigma, int family, real nu) {
    int N = rows(y);
    vector[N] ll;
    for (n in 1:N) {
      if (family == 1) ll[n] = normal_lpdf(y[n] | mu[n], sigma);
      else if (family == 2) ll[n] = lognormal_lpdf(y[n] | mu[n], sigma);
      else ll[n] = student_t_lpdf(y[n] | nu, mu[n], sigma);
    }
    return ll;
  }
}
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> subj;
  vector[N] x;                         // days of sleep deprivation
  vector[N] y;                         // reaction time (or its log)
  int<lower=1, upper=3> family;        // 1 normal, 2 lognormal, 3 Student t
  int<lower=0, upper=2> K;             // varying effects: none, intercept, intercept and slope
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=0, upper=1> prior_b_t;     // 0: normal, 1: Student t with 7 degrees of freedom
  real<lower=0> prior_sigma_rate;
  vector<lower=0>[2] prior_sd_rate;
  int<lower=0, upper=1> prior_only;
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  real xbar = mean(x);
  vector[N] xc = x - xbar;
}
parameters {
  real Intercept;                      // intercept at the mean of x
  real b;
  real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=1> nu;
  vector<lower=0>[K] sd_subj;
  cholesky_factor_corr[K] L;
  matrix[K, J] z;
}
transformed parameters {
  matrix[J, K] r = (diag_pre_multiply(sd_subj, L) * z)';
  vector[N] mu = Intercept + b * xc;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd)
                + (prior_b_t == 1 ? student_t_lpdf(b | 7, 0, prior_b_sd) : normal_lpdf(b | 0, prior_b_sd))
                + exponential_lpdf(sigma | prior_sigma_rate);
  if (K >= 1) {
    mu += r[subj, 1];
    lprior += exponential_lpdf(sd_subj | prior_sd_rate[1:K]);
  }
  if (K == 2) {
    mu += r[subj, 2] .* x;
    lprior += lkj_corr_cholesky_lpdf(L | 1);
  }
  if (family == 3) lprior += gamma_lpdf(nu[1] | 2, 0.1);
}
model {
  target += lprior;
  to_vector(z) ~ std_normal();
  if (!prior_only) target += dot_product(w, pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1));
}
generated quantities {
  real b0 = Intercept - b * xbar;      // intercept at day 0
  real cor = K == 2 ? multiply_lower_tri_self_transpose(L)[1, 2] : 0;
  vector[N] log_lik = pointwise_ll(y, mu, sigma, family, family == 3 ? nu[1] : 1);
  vector[N] y_rep;
  for (n in 1:N) {
    if (family == 1) y_rep[n] = normal_rng(mu[n], sigma);
    else if (family == 2) {
      real ly = normal_rng(mu[n], sigma);
      y_rep[n] = ly < 700 ? exp(ly) : positive_infinity();
    } else y_rep[n] = student_t_rng(nu[1], mu[n], sigma);
  }
}
";

# ╔═╡ e63ad7ad-f6d0-4160-af4d-4b72c1123192
begin
	sleep_model = StanModel("sleep", stan_sleep)
	# data for the Stan program; the defaults are the priors of the book's first model
	sleep_data(; y = Float64.(sleep.reaction), family = 1, K = 0, prior_int_mean = 250.0, prior_int_sd = 100.0, prior_b_sd = 20.0,
		prior_b_t = 0, prior_sigma_rate = 0.02, prior_sd_rate = [0.04, 0.04], prior_only = 0, w = ones(nrow(sleep))) =
		(N = nrow(sleep), J = length(subjects), subj = sleep.j, x = Float64.(sleep.days), y, family, K,
		 prior_int_mean, prior_int_sd, prior_b_sd, prior_b_t, prior_sigma_rate, prior_sd_rate, prior_only, w)
	fit_sleep(; seed = 1234, kwargs...) = stan(sleep_model, Sample(); data = sleep_data(; kwargs...), seed)
	draws_of(post, name, n) = Matrix(post[:, ["$name.$i" for i in 1:n]])
	# posterior summary in the style of brms
	function brms_summary(fit, vars)
		post = posterior_df(fit)
		DataFrame([(parameter = v, Estimate = mean(post[:, v]), Est_Error = std(post[:, v]),
			l_95 = quantile(post[:, v], 0.025), u_95 = quantile(post[:, v], 0.975)) for v in vars])
	end
end;

# ╔═╡ 8c8412a7-557a-44d1-bc42-57d253fe9c60
md" #### Figure 17.1: the sleep deprivation data."

# ╔═╡ ebf45ac0-dc71-4baa-badf-4722b63c7c73
let
	f = Figure(; size = (1100, 520))
	for (j, s) in enumerate(subjects)
		ax = Axis(f[(j - 1) ÷ 6 + 1, (j - 1) % 6 + 1]; title = string(s), xticks = 0:2:7, ylabel = (j - 1) % 6 == 0 ? "Reaction time (ms)" : "")
		dj = sleep[sleep.j .== j, :]
		scatter!(ax, dj.days, dj.reaction; color = :black, markersize = 6)
		ylims!(ax, 150, 500)
	end
	f
end

# ╔═╡ e7a1a63f-12a2-49a9-990d-191e1510cef1
md"
### The first model

``y_n \sim \text{normal}(b^c_0 + b_1 (x_n - \bar x), \sigma)`` with ``b^c_0 \sim \text{normal}(250, 100)``, ``b_1 \sim \text{normal}(0, 20)`` and ``\sigma \sim \text{exponential}(1/50)``. The 95% central interval of the exponential(1/50) prior:
"

# ╔═╡ e200224b-42eb-4c08-97d1-c49585cb726e
quantile.(Exponential(50), [0.025, 0.975])

# ╔═╡ 841d5312-6ad2-43f2-9b29-4bcd3c79cb3e
md" #### Figure 17.2: prior predictive check with 100 prior draws."

# ╔═╡ 24c13b29-45a8-4af4-a378-e1c5a5bb39aa
begin
	fit1_prior = fit_sleep(; prior_only = 1)
	let yrep = draws_of(posterior_df(fit1_prior), "y_rep", nrow(sleep))
		f = Figure(; size = (650, 380))
		ax = Axis(f[1, 1]; xlabel = "Reaction time (ms)", title = "Prior predictive check")
		hideydecorations!(ax)
		for s in 1:40:4000
			d = kde(yrep[s, :])
			lines!(ax, d.x, d.density; color = (:lightblue, 0.6))
		end
		d = kde(sleep.reaction)
		lines!(ax, d.x, d.density; color = :darkblue, linewidth = 2)
		xlims!(ax, -600, 1000)
		ylims!(ax, 0, 0.02)
		f
	end
end

# ╔═╡ 268aebce-774c-4088-a9ec-428014e4d665
md"
The prior predictive distribution is wider than the data, but does not include absurd reaction times such as seconds; it does include some negative ones.
"

# ╔═╡ 9df852a5-effd-41cc-ab2f-fac7299b77a3
begin
	fit1 = fit_sleep()
	brms_summary(fit1, ["b0", "b", "sigma"])
end

# ╔═╡ c609bae9-14f0-4f14-b5ba-601fd81eb4e6
md"
The book reports ``b_0`` (Intercept) 268.17 (7.80), ``b_1`` (Days) 11.34 (1.88) and ``\sigma`` 51.21 (3.14).
"

# ╔═╡ 9488945d-a14d-41d0-b561-4fd467d1692b
let post = posterior_df(fit1)
	f = Figure(; size = (650, 400))
	ax = Axis(f[1, 1]; xlabel = "Days of sleep deprivation", ylabel = "Reaction time (ms)")
	xs = 0:0.1:7
	mu = [post.b0[s] + post.b[s] * x for s in 1:nrow(post), x in xs]
	band!(ax, xs, [quantile(c, 0.025) for c in eachcol(mu)], [quantile(c, 0.975) for c in eachcol(mu)]; color = (:steelblue, 0.3))
	lines!(ax, xs, vec(median(mu; dims = 1)); color = :steelblue)
	scatter!(ax, sleep.days, sleep.reaction; color = :black, markersize = 5)
	f
end

# ╔═╡ 921c9650-fdb1-49a0-bf05-b937b8d5525d
md"
### Prior sensitivity

Figures 17.3 and 17.4: the posterior under power-scaled priors (``\alpha = 0.8`` weakens, ``\alpha = 1.25`` strengthens the prior), for the weakly informative prior, a narrow ``b_1 \sim \text{normal}(0, 1)`` and a narrow but thick-tailed ``b_1 \sim t_7(0, 1)``. The numerical summary is the change of the posterior mean between ``\alpha = 0.8`` and 1.25 in posterior standard deviations, a simpler measure than `priorsense`'s cumulative Jensen-Shannon distance (see also notebook 08.05).
"

# ╔═╡ 533317c6-367f-4f87-b314-bed5344b6f42
begin
	# power-scaling the prior by α reweights the draws with log ratios (α - 1) log p(θ),
	# the likelihood with (α - 1) log p(y | θ) (Section 8.5)
	function powerscale(post, component, α)
		lr = component == :prior ? post.lprior : vec(sum(draws_of(post, "log_lik", nrow(sleep)); dims = 2))
		importance_weights((α - 1) .* lr)
	end
	function powerscale_plot(post, vars; title = "")
		f = Figure(; size = (1000, 300))
		Label(f[0, 1:length(vars)], title; fontsize = 15)
		for (j, v) in enumerate(vars)
			ax = Axis(f[1, j]; title = v)
			hideydecorations!(ax)
			for (α, color) in [(0.8, :red), (1.0, :black), (1.25, :blue)]
				w, k = powerscale(post, :prior, α)
				d = kde(post[:, v]; weights = Weights(w))
				lines!(ax, d.x, d.density; color, label = "α = $α" * (α == 1 ? "" : ", k = $(round(k; digits = 2))"))
			end
			axislegend(ax; position = :rt, labelsize = 10)
		end
		f
	end
	# the change in the posterior mean between α = 0.8 and α = 1.25, in posterior sds
	function powerscale_table(post, vars)
		DataFrame(map(vars) do v
			shift(c) = (sum(powerscale(post, c, 1.25)[1] .* post[:, v]) - sum(powerscale(post, c, 0.8)[1] .* post[:, v])) / std(post[:, v])
			ps, ls = shift(:prior), shift(:likelihood)
			(variable = v, prior_sensitivity = round(ps; digits = 3), likelihood_sensitivity = round(ls; digits = 3),
			 diagnosis = abs(ps) > 0.1 && abs(ls) > 0.1 ? "possible prior-data conflict" : abs(ps) > 0.1 ? "prior sensitive" : "-")
		end)
	end
end;

# ╔═╡ ee1b080e-17c9-459e-80d9-d82b2c79a363
begin
	fit2 = fit_sleep(; prior_b_sd = 1.0)
	fit2b = fit_sleep(; prior_b_sd = 1.0, prior_b_t = 1)
	ps_fits = ["normal(0, 20)" => posterior_df(fit1), "normal(0, 1)" => posterior_df(fit2), "t7(0, 1)" => posterior_df(fit2b)]
	DataFrame([(prior_b1 = l, b0 = mean(p.b0), b1 = mean(p.b), sigma = mean(p.sigma)) for (l, p) in ps_fits])
end

# ╔═╡ 4289325c-9e01-422f-9688-09f48ee5bef7
powerscale_plot(posterior_df(fit1), ["b", "b0", "sigma"]; title = "Figure 17.3: weakly informative priors")

# ╔═╡ 113556f4-9615-4abd-897f-d0b48233d12d
powerscale_plot(posterior_df(fit2), ["b", "b0", "sigma"]; title = "Figure 17.4: narrow normal(0, 1) prior on b₁")

# ╔═╡ a3c907e7-599d-4e49-bb9d-aaa30c2c0935
powerscale_plot(posterior_df(fit2b), ["b", "b0", "sigma"]; title = "Narrow t₇(0, 1) prior on b₁")

# ╔═╡ 6d77c17f-c165-41aa-8042-7825dfe03cb0
reduce(vcat, [insertcols!(powerscale_table(p, ["b0", "b", "sigma"]), 1, :prior_b1 => l) for (l, p) in ps_fits])

# ╔═╡ 2aa9f7f9-048f-44a0-9cc8-e34191e3fe4d
md"
With the weakly informative priors the posterior does not react to power scaling of the prior. The narrow normal prior pulls the slope to about 2.3 ms per day, and the slope (and with it the intercept and ``\sigma``) is sensitive to both the prior and the likelihood: a prior-data conflict. With the ``t_7(0, 1)`` prior, which is close to a normal(0, 1.2) in the center but has thicker tails, the likelihood takes over much of the way: the slope is 8.1.

The book reports a slope of 3.8 (2.0, 5.4) for the normal(0, 1) prior and 9.2 (6.6, 11.7) for the ``t_7(0, 1)`` prior. Those numbers are reproduced (3.8 and 9.2) when the models are fitted to all ten days of the data instead of days 2-9: the book apparently fitted these two models to the unfiltered data, where the longer range of days makes the likelihood for the slope about twice as informative. With the filtered data used here, the ``t_7`` posterior is still sensitive to the prior: the thick tails let the data pull the slope away from 0, but 8 days of data are not enough to escape the prior completely.
"

# ╔═╡ 8b6117e5-20a6-4cf4-b7ee-7b37b33fed78
let
	x = -4:0.01:4
	f = Figure(; size = (600, 350))
	ax = Axis(f[1, 1]; xlabel = "b₁", ylabel = "Density")
	lines!(ax, x, pdf.(Normal(0, 1), x); label = "normal(0, 1)")
	lines!(ax, x, pdf.(TDist(7), x); label = "Student-t(7, 0, 1)")
	axislegend(ax)
	f
end

# ╔═╡ Cell order:
# ╠═b25ed5cf-976e-4853-a591-062ca1661e02
# ╠═f1d3f1c3-b9e2-4466-a3ac-de582675cb74
# ╠═e004d094-e847-4776-aa65-cc03a3551fd1
# ╟─711260ef-cfe0-446c-9964-8a9fc4a5f767
# ╟─abc59613-b297-449f-8b3f-216d4e53777b
# ╠═dd3b2e6b-74ad-48e0-afe3-aa4669188185
# ╟─e244e492-31bc-4a50-a70f-e4e574f8be1e
# ╠═ec54478f-1926-4e48-9d44-acf569bb2b9c
# ╟─1661e9a1-c998-42c3-ab89-9057090d98a5
# ╠═055ea586-8155-4a1e-bd72-bc7ccc97945c
# ╠═e63ad7ad-f6d0-4160-af4d-4b72c1123192
# ╟─8c8412a7-557a-44d1-bc42-57d253fe9c60
# ╠═ebf45ac0-dc71-4baa-badf-4722b63c7c73
# ╟─e7a1a63f-12a2-49a9-990d-191e1510cef1
# ╠═e200224b-42eb-4c08-97d1-c49585cb726e
# ╟─841d5312-6ad2-43f2-9b29-4bcd3c79cb3e
# ╠═24c13b29-45a8-4af4-a378-e1c5a5bb39aa
# ╟─268aebce-774c-4088-a9ec-428014e4d665
# ╠═9df852a5-effd-41cc-ab2f-fac7299b77a3
# ╟─c609bae9-14f0-4f14-b5ba-601fd81eb4e6
# ╠═9488945d-a14d-41d0-b561-4fd467d1692b
# ╟─921c9650-fdb1-49a0-bf05-b937b8d5525d
# ╠═533317c6-367f-4f87-b314-bed5344b6f42
# ╠═ee1b080e-17c9-459e-80d9-d82b2c79a363
# ╠═4289325c-9e01-422f-9688-09f48ee5bef7
# ╠═113556f4-9615-4abd-897f-d0b48233d12d
# ╠═a3c907e7-599d-4e49-bb9d-aaa30c2c0935
# ╠═6d77c17f-c165-41aa-8042-7825dfe03cb0
# ╟─2aa9f7f9-048f-44a0-9cc8-e34191e3fe4d
# ╠═8b6117e5-20a6-4cf4-b7ee-7b37b33fed78
