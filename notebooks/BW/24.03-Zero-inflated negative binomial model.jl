### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 78790d5f-77ac-4089-8226-58a39f885627
using Pkg

# ╔═╡ 3c3ed97e-7076-4d1e-994e-1763782c94d7
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 58e42189-3f83-4137-81eb-a08e87bdff4c
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 2732ca6b-2ca8-4234-8d59-4d12b14d6446
md" ## Chapter 24.5 - Leave-one-out cross validation model checking and comparison, roaches: zero-inflated negative binomial model."

# ╔═╡ 9774a443-ff2a-499f-9908-7d8a65b67279
md" ##### Set page layout for notebook."

# ╔═╡ 4175af18-c9b3-4256-bdfd-c6f495adc4ef
notebook_layout()

# ╔═╡ f966d948-849e-427c-aa46-da975afd9e48
md"""
Section 24.5 of the book: a zero-inflated negative binomial model, its calibration, the treatment effect as a ratio of expected numbers of roaches, prior sensitivity, and the predictive relevance of the treatment.
"""

# ╔═╡ e6a98709-69a1-49c3-97c1-553a7f4f9406
begin
	roaches = CSV.read(bw_datadir("roaches", "roaches.csv"), DataFrame)
	roaches.sqrt_roach1 = sqrt.(roaches.roach1)
	X_full = hcat(roaches.sqrt_roach1, roaches.treatment, roaches.senior)
	y = roaches.y
	N = length(y)
	(apartments = N, zeros = mean(y .== 0), max = maximum(y))
end

# ╔═╡ 1829b750-597f-4565-a8a4-4c26041d958f
md"
### The models

One Stan program for the four models of the chapter, with `brms`-like priors: ``t_3(0, 2.5)`` on the intercept for centered predictors, normal(0, 1) on the coefficients, inverse-gamma(0.4, 0.3) on the negative binomial shape, ``t_3^+(0, 2.5)`` on the scale of the varying intercepts, and normal(0, 1) on the zero-inflation intercept and coefficients. The log of the exposure is an offset (also in the zero-inflation part, as in the book's `brms` formula). The likelihood weights `w` allow leaving observations out for exact LOO and ``K``-fold cross validation. For the varying-intercept model, `log_lik` integrates each intercept out with `integrate_1d` (Section 24.4) and `log_lik_cond` is conditional on it; `y_loorep` draws a new intercept. `ratio` is the expected number of roaches with vs. without treatment, over the 262 apartments.
"

# ╔═╡ c8f8de32-70f5-41be-907a-dccb97bd3386
stan_roaches = "
functions {
  // normal prior of a varying intercept times its Poisson likelihood, to integrate the intercept out
  real integrand(real z, real notused, array[] real theta, array[] real X_i, array[] int y_i) {
    real p = exp(normal_lpdf(z | 0, theta[1]) + poisson_log_lpmf(y_i[1] | z + theta[2]));
    return (is_inf(p) || is_nan(p)) ? 0 : p;
  }
  // Poisson and negative binomial draws, with the rate capped below the limit of poisson_rng
  int pois_rng(real eta) {
    return poisson_rng(fmin(exp(eta), 1e9));
  }
  int nb_rng(real eta, real shape) {
    return poisson_rng(fmin(gamma_rng(shape, shape / exp(eta)), 1e9));
  }
  real roach_lpmf(int y, int family, real eta, real shape, real eta_zi) {
    if (family == 1 || family == 3) return poisson_log_lpmf(y | eta);
    if (family == 2) return neg_binomial_2_log_lpmf(y | eta, shape);
    if (y == 0)
      return log_sum_exp(log_inv_logit(eta_zi), log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(0 | eta, shape));
    return log1m_inv_logit(eta_zi) + neg_binomial_2_log_lpmf(y | eta, shape);
  }
}
data {
  int<lower=1, upper=4> family;   // 1 Poisson, 2 negative binomial, 3 Poisson with varying intercepts, 4 zero-inflated negative binomial
  int<lower=1> N;
  int<lower=0> K;
  matrix[N, K] X;
  array[N] int<lower=0> y;
  vector[N] offs;                  // log(exposure2)
  vector<lower=0>[N] w;            // likelihood weights, 0 leaves an observation out
  int<lower=0, upper=K> k_treat;   // column of the treatment indicator (0: none)
  real<lower=0> reltol;            // relative tolerance of integrate_1d
}
transformed data {
  int is_nb = family == 2 || family == 4;
  int is_vi = family == 3;
  int is_zi = family == 4;
  row_vector[K] Xmean;
  matrix[N, K] Xc;
  for (k in 1:K) {
    Xmean[k] = mean(X[, k]);
    Xc[, k] = X[, k] - Xmean[k];
  }
}
parameters {
  real Intercept;                        // for centered predictors, as brms
  vector[K] b;
  array[is_nb] real<lower=0> shape;
  array[is_vi] real<lower=0> sd_id;
  vector[is_vi ? N : 0] z_id;
  array[is_zi] real zi_Intercept;
  vector[is_zi ? K : 0] b_zi;
}
transformed parameters {
  vector[N] eta_fixed = Intercept + Xc * b + offs;
  vector[N] eta = is_vi ? eta_fixed + sd_id[1] * z_id : eta_fixed;
  vector[N] eta_zi = is_zi ? zi_Intercept[1] + Xc * b_zi + offs : rep_vector(0, N);
  real shape_ = is_nb ? shape[1] : 1;
  real lprior = student_t_lpdf(Intercept | 3, 0, 2.5) + normal_lpdf(b | 0, 1);
  if (is_nb) lprior += inv_gamma_lpdf(shape[1] | 0.4, 0.3);
  if (is_vi) lprior += student_t_lpdf(sd_id[1] | 3, 0, 2.5);
  if (is_zi) lprior += normal_lpdf(zi_Intercept[1] | 0, 1) + normal_lpdf(b_zi | 0, 1);
}
model {
  target += lprior;
  z_id ~ std_normal();
  for (i in 1:N) target += w[i] * roach_lpmf(y[i] | family, eta[i], shape_, eta_zi[i]);
}
generated quantities {
  real b_Intercept = Intercept - Xmean * b;
  vector[N] log_lik;           // for family 3 with the varying intercept integrated out
  vector[N] log_lik_cond;      // conditional on the varying intercepts
  array[N] int y_rep;
  array[N] int y_loorep;       // family 3: a new varying intercept, for integrated LOO
  real ratio = 0;              // expected roaches with vs without treatment
  for (i in 1:N) {
    log_lik_cond[i] = roach_lpmf(y[i] | family, eta[i], shape_, eta_zi[i]);
    if (is_vi) {
      log_lik[i] = log(integrate_1d(integrand, negative_infinity(), positive_infinity(),
                                    {sd_id[1], eta_fixed[i]}, {0.0}, {y[i]}, reltol));
      y_loorep[i] = pois_rng(normal_rng(0, sd_id[1]) + eta_fixed[i]);
    } else {
      log_lik[i] = log_lik_cond[i];
    }
    if (family == 1 || family == 3) y_rep[i] = pois_rng(eta[i]);
    else if (is_zi && bernoulli_logit_rng(eta_zi[i])) y_rep[i] = 0;
    else y_rep[i] = nb_rng(eta[i], shape_);
    if (!is_vi) y_loorep[i] = y_rep[i];
  }
  if (k_treat > 0) {
    real e0 = 0;
    real e1 = 0;
    for (i in 1:N) {
      real d = -b[k_treat] * X[i, k_treat];
      real p0 = is_zi ? 1 - inv_logit(eta_zi[i] - b_zi[k_treat] * X[i, k_treat]) : 1;
      real p1 = is_zi ? 1 - inv_logit(eta_zi[i] + b_zi[k_treat] * (1 - X[i, k_treat])) : 1;
      e0 += p0 * exp(eta[i] + d);
      e1 += p1 * exp(eta[i] + d + b[k_treat]);
    }
    ratio = e1 / e0;
  }
}
";

# ╔═╡ 6388b20f-f827-412b-8c4d-e8037a615a38
begin
	m_roach = StanModel("roaches", stan_roaches)
	roach_data(family; X = X_full, k_treat = 2) = (family = family, N = N, K = size(X, 2), X = X, y = y,
		offs = log.(roaches.exposure2), w = ones(N), k_treat = k_treat, reltol = 1e-6)
	cols(post, name) = Matrix(post[:, [c for c in names(post) if startswith(c, name * ".")]])
	function fit_roach(data; seed = 1, sampler = Sample())
		post = posterior_df(stan(m_roach, sampler; data, seed))
		elpd, loos, ks = psisloo(cols(post, "log_lik"))
		(post = post, loos = loos, ks = ks)
	end
	lme(x) = maximum(x) + log(mean(exp.(x .- maximum(x))))
	# exact refits (as reloo in brms) for the observations with Pareto k above 0.7
	function reloo(data, fit; threshold = 0.7, seed = 1)
		bad = findall(>(threshold), fit.ks)
		loos = copy(fit.loos)
		new = asyncmap(bad; ntasks = 4) do i
			w = ones(N); w[i] = 0
			lme(posterior_df(stan(m_roach, Sample(); data = merge(data, (w = w,)), seed))[:, "log_lik.$i"])
		end
		loos[bad] = new
		(loos = loos, refits = length(bad))
	end
	# K-fold cross validation with random folds
	function kfold(data; K = 10, seed = 1, sampler = Sample())
		fold = shuffle(Xoshiro(seed), repeat(1:K; outer = cld(N, K))[1:N])
		elpds = zeros(N)
		res = asyncmap(1:K; ntasks = 4) do k
			w = Float64.(fold .!= k)
			post = posterior_df(stan(m_roach, sampler; data = merge(data, (w = w,)), seed))
			out = findall(==(k), fold)
			ll = Matrix(post[:, ["log_lik.$i" for i in out]])
			# a draw where integrate_1d failed has non-finite log_lik values; leave it out
			ok = [all(isfinite, r) for r in eachrow(ll)]
			(out, [lme(c) for c in eachcol(ll[ok, :])], count(!, ok))
		end
		for (out, e, _) in res
			elpds[out] = e
		end
		(elpds = elpds, dropped_draws = sum(last.(res)))
	end
	# randomized PIT values of discrete observations, with weights (one column per observation)
	function pit_discrete(yrep, y, W; rng = Xoshiro(1))
		[sum(W[:, i] .* (yrep[:, i] .< y[i])) + rand(rng) * sum(W[:, i] .* (yrep[:, i] .== y[i])) for i in eachindex(y)]
	end
	function pit_ecdf!(ax, pit)
		z, lo, hi = pit_ecdf_band(length(pit))
		band!(ax, z, lo .- z, hi .- z; color = (:steelblue, 0.25))
		lines!(ax, z, [count(<=(zi), pit) / length(pit) for zi in z] .- z; color = :black)
		ax
	end
	uniform_weights(n_draws) = fill(1 / n_draws, n_draws, N)
	# kernel density estimates of the data and 20 replicated datasets, square root scale on x
	function dens_overlay!(ax, yrep, y)
		for s in round.(Int, range(1, size(yrep, 1); length = 20))
			d = kde(Float64.(yrep[s, :]); boundary = (0, 450))
			lines!(ax, d.x, d.density; color = (:lightblue, 0.6))
		end
		d = kde(Float64.(y); boundary = (0, 450))
		lines!(ax, d.x, d.density; color = :darkblue, linewidth = 2)
		xlims!(ax, 0, 400)
		ax
	end
	# discrete rootogram: frequencies of each count in the replicates (mean and 95% interval) and in the data
	function rootogram!(ax, yrep, y; maxy = 400)
		vals = 0:maxy
		F = zeros(size(yrep, 1), length(vals))
		for s in axes(yrep, 1), v in yrep[s, :]
			v <= maxy && (F[s, v + 1] += 1)
		end
		obs = [count(==(v), y) for v in vals]
		lo = [quantile(c, 0.025) for c in eachcol(F)]
		hi = [quantile(c, 0.975) for c in eachcol(F)]
		inside = lo .<= obs .<= hi
		rangebars!(ax, vals, lo, hi; color = (:steelblue, 0.5))
		scatter!(ax, vals, vec(mean(F; dims = 1)); color = :steelblue, markersize = 4)
		keep = obs .> 0
		scatter!(ax, vals[keep], obs[keep]; color = ifelse.(inside[keep], :black, :red), markersize = 6)
		ax
	end
	# observations and 50% and 90% posterior predictive intervals, square root scale
	function intervals!(ax, yrep, y)
		q(p) = [quantile(c, p) for c in eachcol(yrep)]
		rangebars!(ax, 1:N, q(0.05), q(0.95); color = (:lightblue, 0.7))
		rangebars!(ax, 1:N, q(0.25), q(0.75); color = :steelblue, linewidth = 2)
		scatter!(ax, 1:N, y; color = :black, markersize = 4)
		ax
	end
	# densities of the coefficients
	function coef_densities!(ax, post, vars)
		for (k, v) in enumerate(vars)
			d = kde(post[:, v])
			band!(ax, d.x, fill(k, length(d.x)), k .+ 0.8 .* d.density ./ maximum(d.density); color = (:steelblue, 0.6))
		end
		vlines!(ax, 0; color = :grey)
		ax.yticks = (1:length(vars), vars)
		ax
	end
	# LOO probability of a nonzero count, from (replicated) draws and PSIS weights
	loo_nonzero(yrep, W) = vec(sum(W .* (yrep .> 0); dims = 1))
end;

# ╔═╡ d185bb4d-f8f7-4a70-adc2-5bc8e112f505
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

# ╔═╡ f728322c-ee62-4cf5-84a6-3ed5a36b47cf
begin
	fit_p = fit_roach(roach_data(1))
	fit_nb = fit_roach(roach_data(2))
	fit_zinb = fit_roach(roach_data(4))
	reloo_zinb = reloo(roach_data(4), fit_zinb)
	(high_k = count(>(0.7), fit_zinb.ks), elpd_loo = sum(reloo_zinb.loos), p_loo = sum(lme.(eachcol(cols(fit_zinb.post, "log_lik")))) - sum(reloo_zinb.loos),
	 comparison = loo_compare(["Zero-inflated negative binomial" => reloo_zinb.loos, "Negative binomial" => reloo(roach_data(2), fit_nb).loos]))
end

# ╔═╡ c3823d1f-6c2c-42d3-8207-485f9f0656a2
md"
The book: ``-859.1`` (se 37.8), ``p_\text{loo} = 10.2`` (9 parameters), and the negative binomial model ``-23.0`` (7.0): the zero-inflated model predicts clearly better.

#### Figure 24.18: PAV-adjusted reliability diagram of the LOO probabilities of a nonzero count, zero-inflated negative binomial model.
"

# ╔═╡ ab91884e-0a86-45e8-b657-8bbe07562662
let f = Figure(; size = (500, 500))
	W = psis_weights(cols(fit_zinb.post, "log_lik"))[1]
	reliability_diagram!(Axis(f[1, 1]; xlabel = "Predicted probability of non-zero", ylabel = "Conditional event probabilities", aspect = 1),
		loo_nonzero(cols(fit_zinb.post, "y_rep"), W), y .> 0)
	f
end

# ╔═╡ 1b2c5f51-2b82-4e50-b209-305c4c006062
md"
Better calibrated than the negative binomial model (Figure 24.11).

### Posterior analysis

#### Figure 24.19: marginal posteriors of the coefficients of both parts of the model.
"

# ╔═╡ 14425b93-25ea-4711-9122-62808fc94192
let f = Figure(; size = (650, 420))
	ax = coef_densities!(Axis(f[1, 1]), fit_zinb.post, ["b.1", "b.2", "b.3", "b_zi.1", "b_zi.2", "b_zi.3"])
	ax.yticks = (1:6, ["b_sqrt_roach1", "b_treatment", "b_senior", "b_zi_sqrt_roach1", "b_zi_treatment", "b_zi_senior"])
	f
end

# ╔═╡ 24f94950-13c1-4ee0-811b-861fcdcd1863
md"
The negative binomial coefficients are similar to those of the plain negative binomial model; the zero-inflation coefficients have opposite signs, as they predict the extra zeros. The treatment effect is divided between the two parts, so we summarize it by the ratio of the expected numbers of roaches with and without treatment for the 262 apartments.

#### Figures 24.20 and 24.21: posterior of the ratio of expected roaches with vs. without treatment, for the zero-inflated negative binomial model, and compared with the Poisson and negative binomial models.
"

# ╔═╡ 8748edda-8a07-4cc5-bc09-8de62fc02ba7
let f = Figure(; size = (1000, 380))
	ax1 = Axis(f[1, 1]; xlabel = "Ratio of roaches with vs without treatment", title = "ZINB")
	hideydecorations!(ax1)
	hist!(ax1, fit_zinb.post.ratio; bins = 50, color = (:steelblue, 0.6))
	ax2 = Axis(f[1, 2]; xlabel = "Ratio of roaches with vs without treatment")
	for (k, (label, fit)) in enumerate([("Poisson", fit_p), ("NB", fit_nb), ("ZINB", fit_zinb)])
		d = kde(fit.post.ratio)
		band!(ax2, d.x, fill(k, length(d.x)), k .+ 0.8 .* d.density ./ maximum(d.density); color = (:steelblue, 0.6))
	end
	ax2.yticks = (1:3, ["Poisson", "NB", "ZINB"])
	linkxaxes!(ax1, ax2)
	xlims!(ax2, 0, 1)
	f
end

# ╔═╡ 6398a93c-5ef8-4861-bf0d-552d07bcbbab
DataFrame([(model = m, mean = mean(f.post.ratio), q05 = quantile(f.post.ratio, 0.05), q95 = quantile(f.post.ratio, 0.95))
	for (m, f) in [("Poisson", fit_p), ("NB", fit_nb), ("ZINB", fit_zinb)]])

# ╔═╡ e5ee72d1-460a-42b1-9090-3eba5c5a70b1
md"
All models show a benefit of treatment. The Poisson posterior is too narrow (overconfident); the negative binomial and zero-inflated negative binomial posteriors are similar. With randomized treatment, the ratio has a causal interpretation.

### Prior sensitivity

Power-scaling sensitivity of the ratio (the change of its posterior mean between ``\alpha = 0.8`` and 1.25, in posterior sds; the book uses `priorsense`'s CJS distance: prior 0.04, likelihood 0.13):
"

# ╔═╡ 88ab348c-a326-4d9b-b62f-06b2e267c9f4
let post = fit_zinb.post
	ll = vec(sum(cols(post, "log_lik"); dims = 2))
	shift(x, lr) = (sum(importance_weights(0.25 .* lr)[1] .* x) - sum(importance_weights(-0.2 .* lr)[1] .* x)) / std(x)
	(prior = shift(post.ratio, post.lprior), likelihood = shift(post.ratio, ll))
end

# ╔═╡ cfede24e-eeab-4b59-94fc-0a77259a2d5c
md"
No prior sensitivity, and the likelihood is informative.

### Predictive relevance of the treatment
"

# ╔═╡ 40448c51-d14a-4043-8216-eefbcf054c6e
begin
	data_m2 = roach_data(4; X = X_full[:, [1, 3]], k_treat = 0)
	reloo_m2 = reloo(data_m2, fit_roach(data_m2))
	loo_compare(["ZINB full model" => reloo_zinb.loos, "ZINB without treatment" => reloo_m2.loos])
end

# ╔═╡ 1c4a67e7-2551-40ed-a4ee-84d9ab36d754
md"
The book: ``-8.4`` (4.6), so including the treatment improves the predictive performance with about 96% probability (`p_better` of the model without treatment is about 0.04). The normal approximation can be trusted: more than 100 observations, a difference larger than 4, and no clear outliers. Still, the posterior of the treatment effect is more informative than a comparison of predictive performance for single new observations.
"

# ╔═╡ Cell order:
# ╠═78790d5f-77ac-4089-8226-58a39f885627
# ╠═3c3ed97e-7076-4d1e-994e-1763782c94d7
# ╠═58e42189-3f83-4137-81eb-a08e87bdff4c
# ╟─2732ca6b-2ca8-4234-8d59-4d12b14d6446
# ╟─9774a443-ff2a-499f-9908-7d8a65b67279
# ╠═4175af18-c9b3-4256-bdfd-c6f495adc4ef
# ╟─f966d948-849e-427c-aa46-da975afd9e48
# ╠═e6a98709-69a1-49c3-97c1-553a7f4f9406
# ╟─1829b750-597f-4565-a8a4-4c26041d958f
# ╠═c8f8de32-70f5-41be-907a-dccb97bd3386
# ╠═6388b20f-f827-412b-8c4d-e8037a615a38
# ╠═d185bb4d-f8f7-4a70-adc2-5bc8e112f505
# ╠═f728322c-ee62-4cf5-84a6-3ed5a36b47cf
# ╟─c3823d1f-6c2c-42d3-8207-485f9f0656a2
# ╠═ab91884e-0a86-45e8-b657-8bbe07562662
# ╟─1b2c5f51-2b82-4e50-b209-305c4c006062
# ╠═14425b93-25ea-4711-9122-62808fc94192
# ╟─24f94950-13c1-4ee0-811b-861fcdcd1863
# ╠═8748edda-8a07-4cc5-bc09-8de62fc02ba7
# ╠═6398a93c-5ef8-4861-bf0d-552d07bcbbab
# ╟─e5ee72d1-460a-42b1-9090-3eba5c5a70b1
# ╠═88ab348c-a326-4d9b-b62f-06b2e267c9f4
# ╟─cfede24e-eeab-4b59-94fc-0a77259a2d5c
# ╠═40448c51-d14a-4043-8216-eefbcf054c6e
# ╟─1c4a67e7-2551-40ed-a4ee-84d9ab36d754
