### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a304838c-4ec7-4b5b-8cd2-e9e6fe2403f1
using Pkg

# ╔═╡ 2fb2039f-41ee-4704-97c0-13fb176938de
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ cfc5193c-9b21-472b-b601-793aa222e96b
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ e6c03368-ef95-4b63-b5e6-debddba6fb21
md" ## Chapter 24.1-24.2 - Leave-one-out cross validation model checking and comparison, roaches: Poisson and negative binomial models."

# ╔═╡ 98d11eaa-6124-4db8-9769-7d49226e9ec9
md" ##### Set page layout for notebook."

# ╔═╡ 84307c56-dd38-477c-aea4-dd0406fa1754
notebook_layout()

# ╔═╡ 447f175a-9edd-48c8-9ccb-082ee7cbb975
md"""
Sections 24.1 and 24.2 of the book (`roaches/roaches.R`): the number of roaches caught in traps in 262 apartments, with the square root of the pre-treatment count, a treatment indicator and an indicator for senior buildings as predictors and the log of the trapping days as offset. A Poisson and a negative binomial regression, checked with posterior and LOO predictive checks and compared with PSIS-LOO. The book uses moment matching for the observations with high Pareto ``\hat k``; here those observations are refit exactly (as `reloo`).
"""

# ╔═╡ af09fe23-a0b6-4c01-91d9-a1a1cdac4cb4
begin
	roaches = CSV.read(bw_datadir("roaches", "roaches.csv"), DataFrame)
	roaches.sqrt_roach1 = sqrt.(roaches.roach1)
	X_full = hcat(roaches.sqrt_roach1, roaches.treatment, roaches.senior)
	y = roaches.y
	N = length(y)
	(apartments = N, zeros = mean(y .== 0), max = maximum(y))
end

# ╔═╡ bbe57776-2eb9-4a58-bca3-7389d5c0c5c6
md"
### The models

One Stan program for the four models of the chapter, with `brms`-like priors: ``t_3(0, 2.5)`` on the intercept for centered predictors, normal(0, 1) on the coefficients, inverse-gamma(0.4, 0.3) on the negative binomial shape, ``t_3^+(0, 2.5)`` on the scale of the varying intercepts, and normal(0, 1) on the zero-inflation intercept and coefficients. The log of the exposure is an offset (also in the zero-inflation part, as in the book's `brms` formula). The likelihood weights `w` allow leaving observations out for exact LOO and ``K``-fold cross validation. For the varying-intercept model, `log_lik` integrates each intercept out with `integrate_1d` (Section 24.4) and `log_lik_cond` is conditional on it; `y_loorep` draws a new intercept. `ratio` is the expected number of roaches with vs. without treatment, over the 262 apartments.
"

# ╔═╡ 0a8969df-e0c5-4a78-ab16-21ab80f50d10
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

# ╔═╡ cd7a70bf-a98c-40b6-a0fd-d88cc1647da8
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

# ╔═╡ 94836c09-9e48-47a9-aab1-88a756efbced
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

# ╔═╡ 91b053d1-6dd8-47af-a173-23809bf6f8cf
md" ### Poisson model"

# ╔═╡ 4d961c16-d66a-4134-94a2-c78c3e9e7823
begin
	fit_p = fit_roach(roach_data(1))
	reloo_p = reloo(roach_data(1), fit_p)
	(high_k = count(>(0.7), fit_p.ks), elpd_psis = sum(fit_p.loos), elpd_reloo = sum(reloo_p.loos),
	 p_loo = lme.(eachcol(cols(fit_p.post, "log_lik"))) |> sum |> x -> x - sum(reloo_p.loos))
end

# ╔═╡ 87c9bda0-d489-46bf-b454-60cb544f684a
md"
The book (with moment matching): ``\text{elpd\_loo} = -5477.1`` (se 699.9), ``p_\text{loo} = 273.5``. The estimated ``p_\text{loo}`` is far above the 4 parameters: the model is misspecified.

#### Figure 24.1: marginal posteriors of the Poisson coefficients.
"

# ╔═╡ a2debe39-b0fd-46db-8a68-6d1428c49192
let f = Figure(; size = (600, 300))
	coef_densities!(Axis(f[1, 1]), fit_p.post, ["b.1", "b.2", "b.3"])
	f.content[1].yticks = (1:3, ["b_sqrt_roach1", "b_treatment", "b_senior"])
	f
end

# ╔═╡ 66baca10-e9fa-4d1d-b071-5dce71992580
md" #### Figures 24.2 and 24.3: kernel density estimates (square root scale) and discrete rootogram (red: observed frequency outside the 95% interval) for the Poisson model."

# ╔═╡ 02b084d9-9d3e-4f69-9b00-fca231a6b6b3
let f = Figure(; size = (1100, 400))
	yrep = cols(fit_p.post, "y_rep")
	dens_overlay!(Axis(f[1, 1]; xscale = sqrt, xticks = [0, 1, 3, 10, 30, 100, 300], title = "Poisson: y (dark) and yrep"), yrep, y)
	rootogram!(Axis(f[1, 2]; xscale = sqrt, xticks = [0, 10, 50, 100, 200, 400], xlabel = "y", ylabel = "Count", title = "Poisson: discrete rootogram"), yrep, y)
	f
end

# ╔═╡ fc056d04-6a01-44e9-826f-026f754f5547
md"
The replicated data are much less dispersed than the observed data.

#### Comparing Poisson models without one of the predictors

Ignoring the failed posterior predictive check, as the book does for demonstration:
"

# ╔═╡ 4a0a3616-ef55-48e3-8224-f59227109845
begin
	poisson_sub = map([("Poisson full model", [1, 2, 3]), ("Poisson without senior", [1, 2]),
			("Poisson without treatment", [1, 3]), ("Poisson without sqrt(roach1)", [2, 3])]) do (name, ks)
		data = roach_data(1; X = X_full[:, ks], k_treat = something(findfirst(==(2), ks), 0))
		fit = fit_roach(data)
		name => reloo(data, fit).loos
	end
	loo_compare(poisson_sub)
end

# ╔═╡ ccce5c56-df0e-44fa-8319-5ecdf1648498
md"
The book: without senior 0, full model ``-9.8`` (se 180.7), without treatment ``-213.4`` (228.1), without sqrt(roach1) ``-2749.6`` (637.9). Only `sqrt_roach1` seems clearly relevant; the huge standard errors come from the misspecification.

### Negative binomial model
"

# ╔═╡ 7f93865e-b2e8-4a29-8b22-07f0f6672cee
begin
	fit_nb = fit_roach(roach_data(2))
	reloo_nb = reloo(roach_data(2), fit_nb)
	(high_k = count(>(0.7), fit_nb.ks), elpd_psis = sum(fit_nb.loos), elpd_reloo = sum(reloo_nb.loos),
	 p_loo = sum(lme.(eachcol(cols(fit_nb.post, "log_lik")))) - sum(reloo_nb.loos))
end

# ╔═╡ 0a4bc198-9b42-4b35-9f64-3c15c2c24ab0
md"
The book: ``-882.1`` (se 38.3), ``p_\text{loo} = 8.6``, slightly larger than the 5 parameters.

#### Figure 24.4: marginal posteriors of the negative binomial coefficients, much wider than for the Poisson model.
"

# ╔═╡ 8119d8ba-b340-40f7-a52c-1d1966cdc77e
let f = Figure(; size = (600, 300))
	coef_densities!(Axis(f[1, 1]), fit_nb.post, ["b.1", "b.2", "b.3"])
	f.content[1].yticks = (1:3, ["b_sqrt_roach1", "b_treatment", "b_senior"])
	f
end

# ╔═╡ ac3874b6-0f3d-4da8-a4c7-b3399f0d125c
md" #### Figures 24.5-24.7: kernel density estimates, discrete rootogram and predictive intervals (50% and 90%, square root scale) for the negative binomial model."

# ╔═╡ e3c01299-3a6d-42fd-beb4-3d80996ae994
let f = Figure(; size = (1100, 750))
	yrep = cols(fit_nb.post, "y_rep")
	dens_overlay!(Axis(f[1, 1]; xscale = sqrt, xticks = [0, 1, 3, 10, 30, 100, 300], title = "Negative binomial: y (dark) and yrep"), yrep, y)
	rootogram!(Axis(f[1, 2]; xscale = sqrt, xticks = [0, 10, 50, 100, 200, 400], xlabel = "y", ylabel = "Count", title = "Negative binomial: discrete rootogram"), yrep, y)
	intervals!(Axis(f[2, 1:2]; yscale = sqrt, xlabel = "Data point (index)", title = "Observations and predictive intervals"), yrep, y)
	f
end

# ╔═╡ b81fe3dd-3328-42dd-8e2c-621352599554
md" #### Figures 24.8 and 24.9: PIT-ECDF and LOO-PIT-ECDF (randomized for the discrete counts, as ECDF differences with 95% simultaneous bands)."

# ╔═╡ 988f329d-1565-454e-b357-e0bc19300d90
let f = Figure(; size = (1000, 380))
	yrep = cols(fit_nb.post, "y_rep")
	W_loo = psis_weights(cols(fit_nb.post, "log_lik"))[1]
	pit_ecdf!(Axis(f[1, 1]; title = "Negative binomial: PIT", xlabel = "PIT", ylabel = "ECDF difference"), pit_discrete(yrep, y, uniform_weights(size(yrep, 1))))
	pit_ecdf!(Axis(f[1, 2]; title = "Negative binomial: LOO-PIT", xlabel = "LOO-PIT"), pit_discrete(yrep, y, W_loo))
	f
end

# ╔═╡ 5fb1b7db-1544-4cdd-86b9-8efd2d2f610d
md"
For this rigid model, the PIT and LOO-PIT look the same, and both look fine.

#### PSIS-LOO comparison, with and without the exact refits
"

# ╔═╡ 0ca68bbf-7cd2-4ddb-b639-0326291a7e85
(with_refits = loo_compare(["Poisson full model" => reloo_p.loos, "Negative binomial full model" => reloo_nb.loos]),
 psis_only = loo_compare(["Poisson full model" => fit_p.loos, "Negative binomial full model" => fit_nb.loos]))

# ╔═╡ 5c8496dd-f34f-4e40-bb1c-effa820c381d
md"
The book: ``-4595.1`` (679.8) with moment matching and ``-4574.4`` (674.5) without. The difference is so much larger than any bias from the failing computation that the high ``\hat k`` values do not matter.

#### Figure 24.10: posterior of the negative binomial shape parameter; small values mean much overdispersion, far from Poisson.
"

# ╔═╡ 3217bf13-0f6d-4f62-b898-8f2f139e0143
let f = Figure(; size = (600, 300))
	ax = Axis(f[1, 1]; xlabel = "shape")
	hideydecorations!(ax)
	d = kde(fit_nb.post[:, "shape.1"])
	band!(ax, d.x, zero(d.x), d.density; color = (:steelblue, 0.5))
	f
end

# ╔═╡ 88f45131-8879-497c-afbd-d2fe845700b3
md" #### Figure 24.11: PAV-adjusted reliability diagram of the LOO predictive probabilities of a nonzero count, negative binomial model."

# ╔═╡ 11831dc4-fcea-41ee-889c-9ba63caf74b4
let f = Figure(; size = (500, 500))
	W_loo = psis_weights(cols(fit_nb.post, "log_lik"))[1]
	reliability_diagram!(Axis(f[1, 1]; xlabel = "Predicted probability of non-zero", ylabel = "Conditional event probabilities", aspect = 1),
		loo_nonzero(cols(fit_nb.post, "y_rep"), W_loo), y .> 0)
	f
end

# ╔═╡ f801f252-4c42-402a-a1de-0da0e9775248
md"
36% of the counts are zero; the predicted probabilities of a nonzero count show some miscalibration, which motivates the zero-inflated model of notebook 24.03.
"

# ╔═╡ Cell order:
# ╠═a304838c-4ec7-4b5b-8cd2-e9e6fe2403f1
# ╠═2fb2039f-41ee-4704-97c0-13fb176938de
# ╠═cfc5193c-9b21-472b-b601-793aa222e96b
# ╟─e6c03368-ef95-4b63-b5e6-debddba6fb21
# ╟─98d11eaa-6124-4db8-9769-7d49226e9ec9
# ╠═84307c56-dd38-477c-aea4-dd0406fa1754
# ╟─447f175a-9edd-48c8-9ccb-082ee7cbb975
# ╠═af09fe23-a0b6-4c01-91d9-a1a1cdac4cb4
# ╟─bbe57776-2eb9-4a58-bca3-7389d5c0c5c6
# ╠═0a8969df-e0c5-4a78-ab16-21ab80f50d10
# ╠═cd7a70bf-a98c-40b6-a0fd-d88cc1647da8
# ╠═94836c09-9e48-47a9-aab1-88a756efbced
# ╟─91b053d1-6dd8-47af-a173-23809bf6f8cf
# ╠═4d961c16-d66a-4134-94a2-c78c3e9e7823
# ╟─87c9bda0-d489-46bf-b454-60cb544f684a
# ╠═a2debe39-b0fd-46db-8a68-6d1428c49192
# ╟─66baca10-e9fa-4d1d-b071-5dce71992580
# ╠═02b084d9-9d3e-4f69-9b00-fca231a6b6b3
# ╟─fc056d04-6a01-44e9-826f-026f754f5547
# ╠═4a0a3616-ef55-48e3-8224-f59227109845
# ╟─ccce5c56-df0e-44fa-8319-5ecdf1648498
# ╠═7f93865e-b2e8-4a29-8b22-07f0f6672cee
# ╟─0a4bc198-9b42-4b35-9f64-3c15c2c24ab0
# ╠═8119d8ba-b340-40f7-a52c-1d1966cdc77e
# ╟─ac3874b6-0f3d-4da8-a4c7-b3399f0d125c
# ╠═e3c01299-3a6d-42fd-beb4-3d80996ae994
# ╟─b81fe3dd-3328-42dd-8e2c-621352599554
# ╠═988f329d-1565-454e-b357-e0bc19300d90
# ╟─5fb1b7db-1544-4cdd-86b9-8efd2d2f610d
# ╠═0ca68bbf-7cd2-4ddb-b639-0326291a7e85
# ╟─5c8496dd-f34f-4e40-bb1c-effa820c381d
# ╠═3217bf13-0f6d-4f62-b898-8f2f139e0143
# ╟─88f45131-8879-497c-afbd-d2fe845700b3
# ╠═11831dc4-fcea-41ee-889c-9ba63caf74b4
# ╟─f801f252-4c42-402a-a1de-0da0e9775248
