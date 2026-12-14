### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 0f773e64-5e29-4b45-a38a-123fb6d92322
using Pkg

# ╔═╡ 12ffd143-b6f9-486b-a673-a99ebc7ee5b4
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 2f9dc677-a3c3-4884-b1e7-490430337216
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ d21de692-5f56-4365-bc04-bb1b853d3c0f
md" ## Chapter 24.3-24.4 - Leave-one-out cross validation model checking and comparison, roaches: Poisson model with varying intercepts."

# ╔═╡ 53de8a7a-736f-4ce7-a970-25902689e79c
md" ##### Set page layout for notebook."

# ╔═╡ 68cfd05e-43f2-4ab1-9d69-72d8fac5b02d
notebook_layout()

# ╔═╡ af49d003-604a-4073-8679-8c60afebb50f
md"""
Sections 24.3 and 24.4 of the book: overdispersion modeled with a varying intercept for each apartment. PSIS-LOO fails for this flexible model, ``K``-fold cross validation works, and integrating each varying intercept out with one-dimensional quadrature makes PSIS-LOO work again.
"""

# ╔═╡ 85c95eb9-ea5f-4e2f-9b99-847e9572628d
begin
	roaches = CSV.read(bw_datadir("roaches", "roaches.csv"), DataFrame)
	roaches.sqrt_roach1 = sqrt.(roaches.roach1)
	X_full = hcat(roaches.sqrt_roach1, roaches.treatment, roaches.senior)
	y = roaches.y
	N = length(y)
	(apartments = N, zeros = mean(y .== 0), max = maximum(y))
end

# ╔═╡ af7dee24-04c1-4abc-ba61-79a0be4d35fd
md"
### The models

One Stan program for the four models of the chapter, with `brms`-like priors: ``t_3(0, 2.5)`` on the intercept for centered predictors, normal(0, 1) on the coefficients, inverse-gamma(0.4, 0.3) on the negative binomial shape, ``t_3^+(0, 2.5)`` on the scale of the varying intercepts, and normal(0, 1) on the zero-inflation intercept and coefficients. The log of the exposure is an offset (also in the zero-inflation part, as in the book's `brms` formula). The likelihood weights `w` allow leaving observations out for exact LOO and ``K``-fold cross validation. For the varying-intercept model, `log_lik` integrates each intercept out with `integrate_1d` (Section 24.4) and `log_lik_cond` is conditional on it; `y_loorep` draws a new intercept. `ratio` is the expected number of roaches with vs. without treatment, over the 262 apartments.
"

# ╔═╡ 9ae3bfdb-ad12-42b7-81d8-a509dd4da573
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

# ╔═╡ e84c60d3-9bc4-415e-b6dd-dfda44862bda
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

# ╔═╡ f724776f-9f4b-4f77-8747-43c89990b888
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

# ╔═╡ 811952b4-223f-4830-b5dc-cdf4ec98bb4f
begin
	# longer run as in the book (4 × 4000 draws, thinned by 4)
	sampler_vi = Sample(; num_samples = 4000, thin = 4)
	fit_pvi = fit_roach(roach_data(3); sampler = sampler_vi)
	fit_nb = fit_roach(roach_data(2))
	elpd_cond, loos_cond, ks_cond = psisloo(cols(fit_pvi.post, "log_lik_cond"))
	(elpd_loo = elpd_cond, p_loo = sum(lme.(eachcol(cols(fit_pvi.post, "log_lik_cond")))) - elpd_cond,
	 k_good = count(<=(0.7), ks_cond), k_bad = count(x -> 0.7 < x <= 1, ks_cond), k_very_bad = count(>(1), ks_cond))
end

# ╔═╡ c0486d3b-9262-4008-ac63-1747dc48b1d1
md"
The book: ``-625.3`` (se 23.9), ``p_\text{loo} = 161.2``, and 68 good, 175 bad and 19 very bad ``\hat k`` values. Removing one observation changes the posterior of its own intercept so much that importance sampling fails. With 194 high ``\hat k`` values exact refits are not an option (the book's moment matching reduces them to 46).

### ``K``-fold cross validation

10 refits, each leaving out 10% of the apartments. For a left-out apartment the predictive density integrates over a new intercept from its prior (`log_lik`).
"

# ╔═╡ 49fc6f46-69e6-472a-a7f5-acba7f910a7c
begin
	t_kfold = @elapsed begin
		kcv_pvi_res = kfold(roach_data(3); sampler = sampler_vi)
		kcv_nb_res = kfold(roach_data(2))
	end
	kcv_pvi, kcv_nb = kcv_pvi_res.elpds, kcv_nb_res.elpds
	(seconds = round(t_kfold), dropped_draws = (pvi = kcv_pvi_res.dropped_draws, nb = kcv_nb_res.dropped_draws),
	 elpd_kfold_nb = sum(kcv_nb), elpd_kfold_pvi = sum(kcv_pvi),
	 psis_loo_nb_vs_kfold_pvi = loo_compare(["Negative binomial" => fit_nb.loos, "Poisson varying intercepts" => kcv_pvi]),
	 kfold_both = loo_compare(["Negative binomial" => kcv_nb, "Poisson varying intercepts" => kcv_pvi]))
end

# ╔═╡ d00ee3d3-3a57-49e4-bb72-52180df59965
md"
The book: ``-0.7`` (7.3) and ``-0.6`` (7.1) for the negative binomial model, and ``\text{elpd\_kfold} = -881.9`` for it. (In a few folds `integrate_1d` failed for a single draw of the varying-intercept model, giving non-finite values for all observations in that draw; such draws are left out, `dropped_draws`.) Here about ``-4.8`` (7.7) and ``-1.7`` (7.1). The predictive density of a left-out apartment integrates over its new intercept exactly, where `brms` `kfold` draws one new intercept per posterior draw; either way, there is little difference between the two models. Ignoring the high ``\hat k`` warnings would have been badly misleading:
"

# ╔═╡ 1e3e18c2-8b69-467c-b5ac-782f4e8cc5bf
loo_compare(["fit_pvi (failing PSIS-LOO)" => loos_cond, "fit_nb" => fit_nb.loos])

# ╔═╡ a05064f6-ad07-4b01-b021-0eeeb4f002c9
md"
The book: ``-275.0`` (18.5) for the negative binomial model, and ``-310.6`` with WAIC.

#### Figures 24.12-24.15: discrete rootogram, PIT-ECDF, predictive intervals and (failing) LOO-PIT-ECDF of the varying-intercept model.
"

# ╔═╡ 9ad0c095-9de0-4bee-ab6b-bb6ba85da5b6
let f = Figure(; size = (1100, 800))
	yrep = cols(fit_pvi.post, "y_rep")
	rootogram!(Axis(f[1, 1]; xscale = sqrt, xticks = [0, 10, 50, 100, 200, 400], xlabel = "y", ylabel = "Count", title = "Discrete rootogram"), yrep, y)
	pit_ecdf!(Axis(f[1, 2]; title = "PIT", xlabel = "PIT", ylabel = "ECDF difference"), pit_discrete(yrep, y, uniform_weights(size(yrep, 1))))
	intervals!(Axis(f[2, 1]; yscale = sqrt, xlabel = "Data point (index)", title = "Observations and predictive intervals"), yrep, y)
	pit_ecdf!(Axis(f[2, 2]; title = "LOO-PIT (PSIS failing)", xlabel = "LOO-PIT", ylabel = "ECDF difference"),
		pit_discrete(yrep, y, psis_weights(cols(fit_pvi.post, "log_lik_cond"))[1]))
	f
end

# ╔═╡ 74a94071-a62f-4ea9-8624-94eea2f9a6fc
md"
The rootogram looks good, but with one parameter per observation the model can represent the observed data; the PIT values pile up near 0.5 (many observations in the middle of their intervals). Posterior predictive checks are likely to fail for flexible models with a large ``p_\text{loo}``, and the LOO-PIT is misleading here because PSIS-LOO fails.

### Integrated LOO

`log_lik` integrates each varying intercept out with `integrate_1d`, and `y_loorep` draws the left-out apartment's intercept from its prior, so the importance ratios no longer depend on the observation's own intercept.
"

# ╔═╡ 859821da-d419-4c18-b90a-d1d1cfb66f58
begin
	elpd_int, loos_int, ks_int = psisloo(cols(fit_pvi.post, "log_lik"))
	(elpd_loo = elpd_int, p_loo = sum(lme.(eachcol(cols(fit_pvi.post, "log_lik")))) - elpd_int, max_k = maximum(ks_int),
	 comparison = loo_compare(["Poisson varying intercepts w. int-LOO" => loos_int, "Negative binomial" => fit_nb.loos]))
end

# ╔═╡ 19e35437-d856-430f-bfdf-0914a4e45221
md"
The book: ``-878.4`` (se 38.2), ``p_\text{loo} = 4.7``, all ``\hat k`` good, and the negative binomial model ``-3.7`` (7.6): close to ``K``-fold cross validation, and only a slight improvement over the negative binomial model.

#### Figures 24.16 and 24.17: LOO-PIT-ECDF and PAV-adjusted reliability diagram (probability of a nonzero count) with integrated LOO.
"

# ╔═╡ 8e06c922-a41f-442a-b00c-5b701a0e8838
let f = Figure(; size = (1000, 450))
	W = psis_weights(cols(fit_pvi.post, "log_lik"))[1]
	yloo = cols(fit_pvi.post, "y_loorep")
	pit_ecdf!(Axis(f[1, 1]; title = "LOO-PIT, integrated LOO", xlabel = "LOO-PIT", ylabel = "ECDF difference"), pit_discrete(yloo, y, W))
	reliability_diagram!(Axis(f[1, 2]; xlabel = "Predicted probability of non-zero", ylabel = "Conditional event probabilities", aspect = 1),
		loo_nonzero(yloo, W), y .> 0)
	f
end

# ╔═╡ e341b83a-6173-4065-9307-e93b816a1e74
md"
The LOO-PIT looks good now, and the calibration of the nonzero probabilities is better than for the negative binomial model.
"

# ╔═╡ Cell order:
# ╠═0f773e64-5e29-4b45-a38a-123fb6d92322
# ╠═12ffd143-b6f9-486b-a673-a99ebc7ee5b4
# ╠═2f9dc677-a3c3-4884-b1e7-490430337216
# ╟─d21de692-5f56-4365-bc04-bb1b853d3c0f
# ╟─53de8a7a-736f-4ce7-a970-25902689e79c
# ╠═68cfd05e-43f2-4ab1-9d69-72d8fac5b02d
# ╟─af49d003-604a-4073-8679-8c60afebb50f
# ╠═85c95eb9-ea5f-4e2f-9b99-847e9572628d
# ╟─af7dee24-04c1-4abc-ba61-79a0be4d35fd
# ╠═9ae3bfdb-ad12-42b7-81d8-a509dd4da573
# ╠═e84c60d3-9bc4-415e-b6dd-dfda44862bda
# ╠═f724776f-9f4b-4f77-8747-43c89990b888
# ╠═811952b4-223f-4830-b5dc-cdf4ec98bb4f
# ╟─c0486d3b-9262-4008-ac63-1747dc48b1d1
# ╠═49fc6f46-69e6-472a-a7f5-acba7f910a7c
# ╟─d00ee3d3-3a57-49e4-bb72-52180df59965
# ╠═1e3e18c2-8b69-467c-b5ac-782f4e8cc5bf
# ╟─a05064f6-ad07-4b01-b021-0eeeb4f002c9
# ╠═9ad0c095-9de0-4bee-ab6b-bb6ba85da5b6
# ╟─74a94071-a62f-4ea9-8624-94eea2f9a6fc
# ╠═859821da-d419-4c18-b90a-d1d1cfb66f58
# ╟─19e35437-d856-430f-bfdf-0914a4e45221
# ╠═8e06c922-a41f-442a-b00c-5b701a0e8838
# ╟─e341b83a-6173-4065-9307-e93b816a1e74
