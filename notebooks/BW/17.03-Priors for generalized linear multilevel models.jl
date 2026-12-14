### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 66426061-b314-40e9-a537-9b754c2ffbf9
using Pkg

# ╔═╡ d93bfd90-9100-4087-a2d9-ba7f9b436efc
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 79238d3f-46bf-49fd-b38f-ad7b9146bce4
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 647f357f-4fed-4faf-b92a-103dcb3105c7
md" ## Chapter 17.3 - Prior specification for regression models, a sleep study: priors for generalized linear multilevel models."

# ╔═╡ 80524498-d422-4275-ab6b-70e2e795bb5c
md" ##### Set page layout for notebook."

# ╔═╡ 5f090a58-3b9a-4b14-8109-9de198f288fa
notebook_layout()

# ╔═╡ aea2f490-201a-4bec-8543-38e543906145
md"""
Section 17.3 of the book: reaction times are positive, so a lognormal data model is a natural choice, but the priors of the linear model make no sense on the log scale (Figure 17.8). New priors for the lognormal regression and the lognormal multilevel model (Figure 17.9).
"""

# ╔═╡ 524a90ba-7332-4939-822b-ce70102ec5c2
begin
	sleep = CSV.read(bw_datadir("sleepstudy", "sleepstudy.csv"), DataFrame)
	# days 0-1 were adaptation and training, day 2 the baseline: drop days 0-1, day 2 becomes day 0
	sleep = filter(:days => >=(2), sleep)
	sleep.days .-= 2
	subjects = unique(sleep.subj)
	sleep.j = indexin(sleep.subj, subjects)
	(N = nrow(sleep), people = length(subjects), days = extrema(sleep.days))
end

# ╔═╡ 98d64c43-2568-47d0-a441-979871d5c11f
md"
All models of the chapter are fitted with one Stan program, which plays the role of the `brms` formulas of the book: a normal, lognormal or Student ``t`` data model (`family`), no varying effects, varying intercepts, or varying intercepts and slopes per person (`K`), and the prior parameters as data. As in `brms`, the predictor is centered, `Intercept` is the intercept at the mean number of days, and `b0` the intercept at day 0. The log prior density `lprior` and the pointwise log likelihood `log_lik` are saved for power-scaling sensitivity analysis and cross validation; `w` can leave observations out of the likelihood.
"

# ╔═╡ f57e2e32-00df-45ff-8b3f-1933726c6dc8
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

# ╔═╡ b1054438-6c71-4376-b9d0-31cc21654e10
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

# ╔═╡ d63bf547-1297-40a5-ae3a-95fcdc7f421e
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

# ╔═╡ 62a22f02-5b9e-4f18-81d3-b50fd689e037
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

# ╔═╡ b97bb885-e069-4a0c-8aa0-ddf1c14b5b4c
md"
### Prior predictive checks

Reusing the priors of the linear model on the log scale gives, on the original scale, reaction times of ``e^{250}`` ms and more. The plots show the mean prior prediction per observation (over the finite draws) against the observed reaction time, both on a log scale.

#### Figure 17.8: priors ln1 (those of the linear model) and ln2.
"

# ╔═╡ a014f900-c05f-48d0-988e-aee91c9894da
begin
	ln1_prior = posterior_df(fit_sleep(; family = 2, prior_only = 1))
	ln2_prior = posterior_df(fit_sleep(; family = 2, prior_only = 1, prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 3.0))
	# log10 of the mean of the finite prior predictive draws, computed on the log scale
	log10_mean_finite(c) = let c = filter(isfinite, c); let l = log.(c), m = maximum(l); (m + log(mean(exp.(l .- m)))) / log(10) end end
	f = Figure(; size = (900, 400))
	for (i, (post, t)) in enumerate([(ln1_prior, "prior ln1"), (ln2_prior, "prior ln2")])
		m = [log10_mean_finite(post[:, "y_rep.$n"]) for n in 1:nrow(sleep)]
		ax = Axis(f[1, i]; xlabel = "log₁₀ y", ylabel = "log₁₀ mean yrep", title = t)
		scatter!(ax, log10.(sleep.reaction), m; color = :black, markersize = 5)
	end
	f
end

# ╔═╡ 8ec4a7b6-3c61-43a6-9514-b3bb8f468b1e
md"
With prior ln1 the mean predictions are hundreds of orders of magnitude off. Prior ln2, ``b^c_0 \sim \text{normal}(5, 0.55)``, ``b_1 \sim \text{normal}(0, 0.2)``, ``\sigma \sim \text{exponential}(3)``, gives mean predictions of the right magnitude: ``e^5 \approx 150`` ms, with ``\pm 2 \times 0.55`` on the log scale covering roughly 50 to 450 ms.
"

# ╔═╡ 2109b882-a768-40d4-8a52-e33854caddb4
begin
	fit_ln2 = fit_sleep(; family = 2, prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 3.0)
	brms_summary(fit_ln2, ["b0", "b", "sigma"])
end

# ╔═╡ f1ad2546-4e96-47eb-b278-24c210d2f759
md"
The book: Intercept 5.53, Days 0.03, ``\sigma`` 0.16. The book's intercept is the one for all ten days of data (the least squares fit to the unfiltered data gives 5.53); with day 2 as day 0 it is 5.59, as for the multilevel model below. A slope of 0.035 on the log scale means about 3.5% slower reactions per day of sleep deprivation.
"

# ╔═╡ a53818f4-f93c-4991-8e90-e8a565af5972
powerscale_plot(posterior_df(fit_ln2), ["b0", "b", "sigma"]; title = "Prior sensitivity, lognormal regression")

# ╔═╡ 6ed51346-cb14-41e4-92c8-10294165e809
md"
### Lognormal multilevel model

Priors: ``b^c_0 \sim \text{normal}(5, 0.55)``, ``b_1 \sim \text{normal}(0, 0.2)``, ``\sigma \sim \text{exponential}(6)``, ``\tau_0 \sim \text{exponential}(6)``, ``\tau_1 \sim \text{exponential}(10)`` and LKJ(1).
"

# ╔═╡ c08bd2bd-5bc9-4c7e-87c8-c846d859449b
begin
	fit5 = fit_sleep(; family = 2, K = 2, prior_int_mean = 5.0, prior_int_sd = 0.55, prior_b_sd = 0.2, prior_sigma_rate = 6.0, prior_sd_rate = [6.0, 10.0])
	brms_summary(fit5, ["sd_subj.1", "sd_subj.2", "cor", "b0", "b", "sigma"])
end

# ╔═╡ 4a2a2db5-c7d0-4ed9-b48a-f585e74335f6
md"
The book: sd(Intercept) 0.13, sd(Days) 0.02, cor 0.04, Intercept 5.59, Days 0.04, ``\sigma`` 0.08.
"

# ╔═╡ 4cf25df4-fdd6-4bfc-aa39-fb40a884ece2
md" #### Figure 17.9: person-specific lines of the lognormal multilevel model (posterior expected reaction time ``e^{\mu + \sigma^2/2}``)."

# ╔═╡ f0900328-99e3-47e5-9443-1ce26dee57f1
person_lines(fit5; lognormal = true, title = "Lognormal model with varying intercepts and slopes")

# ╔═╡ ec013b08-545e-40d4-8a5e-7d5f5b681967
md"
The lines hardly differ from those of the linear multilevel model (notebook 17.02): for 0 to 7 days the effect of sleep deprivation is roughly linear, and all reaction times are far from the lower bound of zero.
"

# ╔═╡ 84fcaae7-d1d5-4acd-9402-b19a8b9aff26
powerscale_table(posterior_df(fit5), ["b0", "b", "sd_subj.1", "sd_subj.2", "cor", "sigma"])

# ╔═╡ 9ac4c8bc-472d-43b8-b904-93ef2fd13a5d
md"
None of the parameters, the hyperparameters included, is sensitive to power scaling of the prior: the particular hyperpriors do not matter much, as long as they are in a reasonable range.
"

# ╔═╡ Cell order:
# ╠═66426061-b314-40e9-a537-9b754c2ffbf9
# ╠═d93bfd90-9100-4087-a2d9-ba7f9b436efc
# ╠═79238d3f-46bf-49fd-b38f-ad7b9146bce4
# ╟─647f357f-4fed-4faf-b92a-103dcb3105c7
# ╟─80524498-d422-4275-ab6b-70e2e795bb5c
# ╠═5f090a58-3b9a-4b14-8109-9de198f288fa
# ╟─aea2f490-201a-4bec-8543-38e543906145
# ╠═524a90ba-7332-4939-822b-ce70102ec5c2
# ╟─98d64c43-2568-47d0-a441-979871d5c11f
# ╠═f57e2e32-00df-45ff-8b3f-1933726c6dc8
# ╠═b1054438-6c71-4376-b9d0-31cc21654e10
# ╠═d63bf547-1297-40a5-ae3a-95fcdc7f421e
# ╠═62a22f02-5b9e-4f18-81d3-b50fd689e037
# ╟─b97bb885-e069-4a0c-8aa0-ddf1c14b5b4c
# ╠═a014f900-c05f-48d0-988e-aee91c9894da
# ╟─8ec4a7b6-3c61-43a6-9514-b3bb8f468b1e
# ╠═2109b882-a768-40d4-8a52-e33854caddb4
# ╟─f1ad2546-4e96-47eb-b278-24c210d2f759
# ╠═a53818f4-f93c-4991-8e90-e8a565af5972
# ╟─6ed51346-cb14-41e4-92c8-10294165e809
# ╠═c08bd2bd-5bc9-4c7e-87c8-c846d859449b
# ╟─4a2a2db5-c7d0-4ed9-b48a-f585e74335f6
# ╟─4cf25df4-fdd6-4bfc-aa39-fb40a884ece2
# ╠═f0900328-99e3-47e5-9443-1ce26dee57f1
# ╟─ec013b08-545e-40d4-8a5e-7d5f5b681967
# ╠═84fcaae7-d1d5-4acd-9402-b19a8b9aff26
# ╟─9ac4c8bc-472d-43b8-b904-93ef2fd13a5d
