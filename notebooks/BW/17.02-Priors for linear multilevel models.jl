### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 1d2c58f2-64da-49f2-9e56-820f3b77378e
using Pkg

# ╔═╡ b9249478-1b4c-475d-bd97-08ec9162f789
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ bb2a8686-e3da-4716-bc04-ad9af5482573
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ a6f9ebe2-b3eb-4d8c-8f1f-9443d3b5fa7d
md" ## Chapter 17.2 - Prior specification for regression models, a sleep study: priors for linear multilevel models."

# ╔═╡ 59a74a02-6b9a-4f69-a032-a8f0f9c46d39
md" ##### Set page layout for notebook."

# ╔═╡ a5c3fba1-3a9a-482c-8ad3-bf7babf89dfa
notebook_layout()

# ╔═╡ d648d546-b86c-4691-b0df-d2c20e8a4325
md"""
Section 17.2 of the book: varying intercepts per person, then varying intercepts and slopes with an LKJ prior on their correlation (Figures 17.5-17.7).
"""

# ╔═╡ 6118a8c9-6a9d-48f0-91cc-0f6eb473e9e3
begin
	sleep = CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame)
	# days 0-1 were adaptation and training, day 2 the baseline: drop days 0-1, day 2 becomes day 0
	sleep = filter(:days => >=(2), sleep)
	sleep.days .-= 2
	subjects = unique(sleep.subj)
	sleep.j = indexin(sleep.subj, subjects)
	(N = nrow(sleep), people = length(subjects), days = extrema(sleep.days))
end

# ╔═╡ c7670d17-004d-4db0-91ce-982df66e4e6d
md"
All models of the chapter are fitted with one Stan program, which plays the role of the `brms` formulas of the book: a normal, lognormal or Student ``t`` data model (`family`), no varying effects, varying intercepts, or varying intercepts and slopes per person (`K`), and the prior parameters as data. As in `brms`, the predictor is centered, `Intercept` is the intercept at the mean number of days, and `b0` the intercept at day 0. The log prior density `lprior` and the pointwise log likelihood `log_lik` are saved for power-scaling sensitivity analysis and cross validation; `w` can leave observations out of the likelihood.
"

# ╔═╡ ba105756-5e02-4f06-942b-7a7818316add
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

# ╔═╡ 6d295f9e-73e5-4370-9921-4084b84547a6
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

# ╔═╡ bbd3083a-9b0f-4744-8c61-8c782817e70e
# person-specific regression lines: posterior median and 95% interval of the expected reaction time
function person_lines(fit; lognormal = false, title = "")
	post = posterior_df(fit)
	J = length(subjects)
	f = Figure(; size = (1100, 560))
	Label(f[0, 1:6], title; fontsize = 15)
	xs = 0:7
	for j in 1:J
		ax = Axis(f[(j - 1) ÷ 6 + 1, (j - 1) % 6 + 1]; title = string(subjects[j]), xticks = 0:2:7,
			ylabel = (j - 1) % 6 == 0 ? "Reaction time (ms)" : "")
		eta = [post.b0[s] + post[s, "r.$j.1"] + (post.b[s] + post[s, "r.$j.2"]) * x for s in 1:nrow(post), x in xs]
		Ey = lognormal ? exp.(eta .+ post.sigma .^ 2 ./ 2) : eta
		band!(ax, xs, [quantile(c, 0.025) for c in eachcol(Ey)], [quantile(c, 0.975) for c in eachcol(Ey)]; color = (:steelblue, 0.3))
		lines!(ax, xs, [median(c) for c in eachcol(Ey)]; color = :steelblue)
		dj = sleep[sleep.j .== j, :]
		scatter!(ax, dj.days, dj.reaction; color = :black, markersize = 5)
		ylims!(ax, 150, 500)
	end
	f
end;

# ╔═╡ 6421aef2-4c68-46f1-a8e7-50cebc8f66b1
md"
### Varying intercepts

``\sigma`` gets an exponential(1/25) prior now that part of the variation is explained by the persons, and the standard deviation of the person intercepts the same prior.
"

# ╔═╡ 928bf148-c832-4bce-a4e7-f711f5a18f69
begin
	fit3 = fit_sleep(; K = 1, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.04])
	brms_summary(fit3, ["sd_subj.1", "b0", "b", "sigma"])
end

# ╔═╡ d8e7c7c9-3f75-420c-9dca-cfdd596f2f46
md"
The book: sd(Intercept) 43.56, Intercept 267.56, Days 11.41, ``\sigma`` 30.46.
"

# ╔═╡ 0a74fe7b-668f-48f6-9268-a5fbd0790e70
md"
### Varying intercepts and slopes

The person-specific intercepts and slopes get a bivariate normal prior with standard deviations ``\tau_0 \sim \text{exponential}(1/25)``, ``\tau_1 \sim \text{exponential}(1/10)`` and an LKJ(1) prior on their correlation matrix. The marginal prior of one correlation under an LKJ(``\eta``) prior on a ``d \times d`` matrix is ``(\rho + 1)/2 \sim \text{beta}(\eta - 1 + d/2, \eta - 1 + d/2)``: uniform for ``d = 2``, but increasingly concentrated around 0 for larger matrices.

#### Figure 17.5: marginal prior of a correlation under LKJ(1).
"

# ╔═╡ 5c674687-8637-40ba-b04d-1b8e95b15460
let
	x = -0.999:0.001:0.999
	f = Figure(; size = (600, 350))
	ax = Axis(f[1, 1]; xlabel = "ρ", ylabel = "Density")
	for d in (2, 5, 10)
		a = 1 + (d - 2) / 2
		lines!(ax, x, pdf.(Beta(a, a), (x .+ 1) ./ 2) ./ 2; label = "d = $d")
	end
	axislegend(ax; position = :lt)
	f
end

# ╔═╡ 43c4cf4e-38e8-4c0b-816f-73c33b2c6593
begin
	fit4 = fit_sleep(; K = 2, prior_sigma_rate = 0.04, prior_sd_rate = [0.04, 0.1])
	brms_summary(fit4, ["sd_subj.1", "sd_subj.2", "cor", "b0", "b", "sigma"])
end

# ╔═╡ 96d7a9ba-06bb-4eff-8830-0f8b41c61886
md"
The book: sd(Intercept) 31.72, sd(Days) 7.25, cor 0.21 (95% interval -0.38 to 0.78), Intercept 267.54, Days 11.26, ``\sigma`` 25.93.
"

# ╔═╡ 7070d787-7bf4-4f9b-bed9-276db5d2b805
md" #### Figure 17.6: person-specific regression lines."

# ╔═╡ 6a0dfa57-c15b-4866-8b44-9b95e9249a08
person_lines(fit4; title = "Linear model with varying intercepts and slopes")

# ╔═╡ 1e002e96-f18a-490d-868e-8d445c89a337
md" #### Figure 17.7: partial pooling of the person-specific coefficients."

# ╔═╡ daac5898-f4be-4ce3-86d8-acdfc1b61a32
let post = posterior_df(fit4)
	J = length(subjects)
	# separate least squares fits per person (no pooling)
	sep = map(1:J) do j
		dj = sleep[sleep.j .== j, :]
		X = [ones(nrow(dj)) dj.days]
		X \ dj.reaction
	end
	pooled = [(mean(post.b0 .+ post[:, "r.$j.1"]), mean(post.b .+ post[:, "r.$j.2"])) for j in 1:J]
	f = Figure(; size = (650, 500))
	ax = Axis(f[1, 1]; xlabel = "Intercept estimate", ylabel = "Slope estimate", title = "Separate fits (open) and multilevel model (filled)")
	for j in 1:J
		lines!(ax, [sep[j][1], pooled[j][1]], [sep[j][2], pooled[j][2]]; color = :grey)
	end
	scatter!(ax, first.(sep), last.(sep); color = :white, strokecolor = :black, strokewidth = 1)
	scatter!(ax, first.(pooled), last.(pooled); color = :black)
	scatter!(ax, [mean(post.b0)], [mean(post.b)]; color = :red, marker = :cross, markersize = 15)
	f
end

# ╔═╡ 546f2029-5841-46e3-ac31-b50971be57f0
md"
The multilevel model pulls the person-specific estimates toward the common intercept and slope (the red cross), the most for persons whose separate estimates are extreme.
"

# ╔═╡ Cell order:
# ╠═1d2c58f2-64da-49f2-9e56-820f3b77378e
# ╠═b9249478-1b4c-475d-bd97-08ec9162f789
# ╠═bb2a8686-e3da-4716-bc04-ad9af5482573
# ╟─a6f9ebe2-b3eb-4d8c-8f1f-9443d3b5fa7d
# ╟─59a74a02-6b9a-4f69-a032-a8f0f9c46d39
# ╠═a5c3fba1-3a9a-482c-8ad3-bf7babf89dfa
# ╟─d648d546-b86c-4691-b0df-d2c20e8a4325
# ╠═6118a8c9-6a9d-48f0-91cc-0f6eb473e9e3
# ╟─c7670d17-004d-4db0-91ce-982df66e4e6d
# ╠═ba105756-5e02-4f06-942b-7a7818316add
# ╠═6d295f9e-73e5-4370-9921-4084b84547a6
# ╠═bbd3083a-9b0f-4744-8c61-8c782817e70e
# ╟─6421aef2-4c68-46f1-a8e7-50cebc8f66b1
# ╠═928bf148-c832-4bce-a4e7-f711f5a18f69
# ╟─d8e7c7c9-3f75-420c-9dca-cfdd596f2f46
# ╟─0a74fe7b-668f-48f6-9268-a5fbd0790e70
# ╠═5c674687-8637-40ba-b04d-1b8e95b15460
# ╠═43c4cf4e-38e8-4c0b-816f-73c33b2c6593
# ╟─96d7a9ba-06bb-4eff-8830-0f8b41c61886
# ╟─7070d787-7bf4-4f9b-bed9-276db5d2b805
# ╠═6a0dfa57-c15b-4866-8b44-9b95e9249a08
# ╟─1e002e96-f18a-490d-868e-8d445c89a337
# ╠═daac5898-f4be-4ce3-86d8-acdfc1b61a32
# ╟─546f2029-5841-46e3-ac31-b50971be57f0
