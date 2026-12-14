### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ f65a78f7-98bc-4087-afdf-b99fc07661be
using Pkg

# ╔═╡ edf74435-d207-4bfb-bcba-b1ef5fee70b0
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 634fe3a3-0f73-4f37-bf6b-e89ca6100bec
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ fdab3b1b-7c82-4390-b246-cf3e82699ca8
md" ## Chapter 18.4 - Predictive model checking and comparison, a clinical trial: sensitivity to the data model and comparing predictive performance."

# ╔═╡ f158520c-0890-4260-8ebb-97bdafc1bce7
md" ##### Set page layout for notebook."

# ╔═╡ 84ddbd38-47d5-4fa4-92c9-99399894a4e3
notebook_layout()

# ╔═╡ 83f11106-f78c-4bde-9bdf-458565f95318
md"""
Sections 18.4 and 18.5 of the book: the treatment effect under normal and beta-binomial models for the 4-week counts and for the 12-week totals (Figure 18.12), and whether the treatment improves predictive performance: log score and absolute error of LOO predictions.
"""

# ╔═╡ 98c74223-1c89-4cd5-8d10-799b49902408
begin
	cu_all = CSV.read(bw_datadir("nabiximols", "nabiximols.csv"), DataFrame)
	cu_df = dropmissing(cu_all, :cu)          # rows with missing cu are not used by the models
	ids = unique(cu_df.id)
	(rows = nrow(cu_df), participants = length(ids), missing_removed = nrow(cu_all) - nrow(cu_df))
end

# ╔═╡ a560e763-5525-484f-b718-cac92ea31bd3
md"
All models are fitted with one Stan program in place of the `brms` formulas of the book: a normal, binomial or beta-binomial (logit link) data model, an optional varying intercept per participant, and priors as data. As in `brms`, the predictors are centered, the prior for `Intercept` is for the centered predictors, and `b_Intercept` is the intercept for the original predictors. The program saves the log prior density `lprior`, the pointwise log likelihood `log_lik` and replicated data `y_rep`; `w` can leave observations out of the likelihood for exact leave-one-out refits.
"

# ╔═╡ 00f899ba-5398-40b3-9cf9-ae8ada6263b8
stan_cannabis_use = "
data {
  int<lower=1> N;
  int<lower=0> P;
  matrix[N, P] X;                      // predictors, without the intercept
  array[N] int<lower=0> y;             // days of cannabis use
  array[N] int<lower=0> trials;        // days asked about
  int<lower=1, upper=3> family;        // 1 normal, 2 binomial, 3 beta-binomial
  vector[N] y_real;                    // the outcome for the normal model (possibly scaled)
  int<lower=0, upper=1> varying;       // varying intercept per person
  int<lower=1> J;
  array[N] int<lower=1, upper=J> id;
  real prior_int_mean;
  real<lower=0> prior_int_sd;
  real<lower=0> prior_b_sd;
  int<lower=1, upper=3> prior_sd_family;  // half Cauchy(loc, scale), half normal(0, scale), half t3(0, scale)
  real prior_sd_loc;
  real<lower=0> prior_sd_scale;
  real<lower=0> prior_sigma_scale;     // half t3(0, scale), the brms default
  vector<lower=0, upper=1>[N] w;       // 0 leaves an observation out of the likelihood
}
transformed data {
  // center the predictors as brms does: the prior on Intercept is for the centered predictors
  row_vector[P] means_X;
  matrix[N, P] Xc;
  for (p in 1:P) {
    means_X[p] = mean(X[:, p]);
    Xc[:, p] = X[:, p] - means_X[p];
  }
}
parameters {
  real Intercept;
  vector[P] b;
  array[family == 1 ? 1 : 0] real<lower=0> sigma;
  array[family == 3 ? 1 : 0] real<lower=0> phi;
  array[varying] real<lower=0> sd_id;
  vector[varying * J] z;
}
transformed parameters {
  vector[N] eta = Intercept + Xc * b;
  real lprior = normal_lpdf(Intercept | prior_int_mean, prior_int_sd) + normal_lpdf(b | 0, prior_b_sd);
  if (varying) {
    eta += sd_id[1] * z[id];
    if (prior_sd_family == 1) lprior += cauchy_lpdf(sd_id[1] | prior_sd_loc, prior_sd_scale);
    else if (prior_sd_family == 2) lprior += normal_lpdf(sd_id[1] | 0, prior_sd_scale);
    else lprior += student_t_lpdf(sd_id[1] | 3, 0, prior_sd_scale);
  }
  if (family == 1) lprior += student_t_lpdf(sigma[1] | 3, 0, prior_sigma_scale);
  if (family == 3) lprior += gamma_lpdf(phi[1] | 0.01, 0.01);
}
model {
  target += lprior;
  z ~ std_normal();
  for (n in 1:N) {
    if (w[n] > 0) {
      if (family == 1) target += normal_lpdf(y_real[n] | eta[n], sigma[1]);
      else if (family == 2) target += binomial_logit_lpmf(y[n] | trials[n], eta[n]);
      else target += beta_binomial_lpmf(y[n] | trials[n], inv_logit(eta[n]) * phi[1], (1 - inv_logit(eta[n])) * phi[1]);
    }
  }
}
generated quantities {
  real b_Intercept = Intercept - means_X * b;   // intercept for the uncentered predictors
  vector[N] log_lik;
  array[N] real y_rep;
  for (n in 1:N) {
    if (family == 1) {
      log_lik[n] = normal_lpdf(y_real[n] | eta[n], sigma[1]);
      y_rep[n] = normal_rng(eta[n], sigma[1]);
    } else if (family == 2) {
      log_lik[n] = binomial_logit_lpmf(y[n] | trials[n], eta[n]);
      y_rep[n] = binomial_rng(trials[n], inv_logit(eta[n]));
    } else {
      real mu = inv_logit(eta[n]);
      log_lik[n] = beta_binomial_lpmf(y[n] | trials[n], mu * phi[1], (1 - mu) * phi[1]);
      y_rep[n] = beta_binomial_rng(trials[n], mu * phi[1], (1 - mu) * phi[1]);
    }
  }
}
";

# ╔═╡ 55da99c2-0397-456c-bc8e-21ce834f98a9
begin
	cu_model = StanModel("cannabis_use", stan_cannabis_use)
	# design matrix of group * week (+ extra columns), with week 0 (or the first week present) as reference
	function design(df; group = true, weeks = sort(unique(df.week))[2:end], extra = String[])
		nab = Float64.(df.group .== "nabiximols")
		cols = Pair{String, Vector{Float64}}[]
		group && push!(cols, "group" => nab)
		for k in weeks
			push!(cols, "week$k" => Float64.(df.week .== k))
		end
		for e in extra
			push!(cols, e => Float64.(df[:, e]))
		end
		if group
			for k in weeks
				push!(cols, "group:week$k" => nab .* (df.week .== k))
			end
		end
		(names = first.(cols), X = reduce(hcat, last.(cols)))
	end
	# brms default scale for sigma and sd priors: max(2.5, mad(y))
	brms_scale(y) = max(2.5, round(1.4826 * median(abs.(y .- median(y))); digits = 1))
	# data for the Stan program
	function cu_data(df, X; y = df.cu, trials = fill(28, nrow(df)), family = 3, y_real = Float64.(y), varying = 1,
			prior_int_mean = 0.0, prior_int_sd = 3.0, prior_b_sd = 3.0, prior_sd_family = 3, prior_sd_loc = 0.0,
			prior_sd_scale = 2.5, prior_sigma_scale = brms_scale(y), w = ones(nrow(df)))
		idx = varying == 1 ? indexin(df.id, unique(df.id)) : ones(Int, nrow(df))
		(N = nrow(df), P = size(X, 2), X, y, trials, family, y_real, varying, J = maximum(idx), id = idx,
		 prior_int_mean, prior_int_sd, prior_b_sd, prior_sd_family, prior_sd_loc, prior_sd_scale, prior_sigma_scale, w)
	end
	fit_cu(data; seed = 1234) = posterior_df(stan(cu_model, Sample(); data, seed))
	draws_of(post, name, n) = Matrix(post[:, ["$name.$i" for i in 1:n]])
	# PSIS-LOO; observations with Pareto k > kmax are refitted without the observation
	function loo_reloo(post, data; kmax = 0.7, reloo = true)
		_, loos, ks = psisloo(draws_of(post, "log_lik", data.N))
		loos = copy(loos)
		bad = reloo ? findall(>(kmax), ks) : Int[]
		refits = asyncmap(bad; ntasks = 4) do i
			w = ones(data.N); w[i] = 0
			lli = fit_cu(merge(data, (; w)))[:, "log_lik.$i"]
			maximum(lli) + log(mean(exp.(lli .- maximum(lli))))
		end
		loos[bad] .= refits
		(loos = loos, ks = ks, refits = length(bad), high_k = count(>(kmax), ks))
	end
end;

# ╔═╡ cc5daf6d-3c86-4309-8979-eb1a905d3cf5
begin
	# ECDF of PIT values with a 95% simultaneous band for uniformity
	function pit_ecdf!(ax, pit)
		z, lo, hi = pit_ecdf_band(length(pit))
		band!(ax, z, lo, hi; color = (:grey, 0.3))
		lines!(ax, [0, 1], [0, 1]; color = :grey)
		e = ecdf(pit)
		lines!(ax, z, e.(z); color = :black)
		ax
	end
	# randomized LOO-PIT for discrete outcomes (Czado, Gneiting and Held 2009)
	function loo_pit_discrete(yrep, y, w; rng = Xoshiro(1))
		map(eachindex(y)) do i
			lo = sum(w[:, i] .* (yrep[:, i] .< y[i]))
			hi = lo + sum(w[:, i] .* (yrep[:, i] .== y[i]))
			lo + rand(rng) * (hi - lo)
		end
	end
	# marginal PIT: each observation against all posterior predictive draws
	function marginal_pit(y, yrep; rng = Xoshiro(1))
		v = vec(yrep)
		map(y) do yi
			lo = mean(v .< yi)
			hi = lo + mean(v .== yi)
			lo + rand(rng) * (hi - lo)
		end
	end
	# data and 3 replicated datasets
	function ppc_hist(post, y; title = "")
		yrep = draws_of(post, "y_rep", length(y))
		f = Figure(; size = (1000, 230))
		Label(f[0, 1:4], title)
		for (k, (v, l)) in enumerate([(y, "y"), [(yrep[s, :], "yrep $s") for s in (1, 1000, 2000)]...])
			ax = Axis(f[1, k]; title = l, xticks = [0, 10, 20, 28])
			hideydecorations!(ax)
			hist!(ax, v; bins = -0.5:1:28.5, color = k == 1 ? :darkblue : :lightblue)
		end
		f
	end
	# observed counts of each value and the median and 90% interval of the replicated counts
	function ppc_bars!(ax, post, y)
		yrep = round.(Int, draws_of(post, "y_rep", length(y)))
		counts = [count(==(v), r) for r in eachrow(yrep), v in 0:28]
		barplot!(ax, 0:28, [count(==(v), y) for v in 0:28]; color = :lightblue, label = "y")
		rangebars!(ax, 0:28, [quantile(c, 0.05) for c in eachcol(counts)], [quantile(c, 0.95) for c in eachcol(counts)]; color = :darkblue)
		scatter!(ax, 0:28, [median(c) for c in eachcol(counts)]; color = :darkblue, markersize = 6, label = "yrep")
		axislegend(ax; position = :ct)
		ax
	end
end;

# ╔═╡ d7560fd7-99a0-438e-828b-f7ed388f5351
begin
	# week 0 becomes a pre-treatment covariate cu_baseline
	cu_df_b = filter(:week => !=(0), cu_df)
	cu_df_b.cu_baseline = [only(cu_df.cu[(cu_df.id .== i) .& (cu_df.week .== 0)]) for i in cu_df_b.id]
	N_b = nrow(cu_df_b)
	d2b = design(cu_df_b; extra = ["cu_baseline"])
	data_bb2b = cu_data(cu_df_b, d2b.X)
	fit_bb2b = fit_cu(data_bb2b)
	(rows = N_b, coefficients = d2b.names)
end

# ╔═╡ d121de5a-099f-40d7-8d62-2484448c9bf5
begin
	# predictors of a new participant with cu_baseline = 28, in the order of the design matrix
	function new_x(names, group, week)
		map(names) do nm
			nm == "group" ? Float64(group == "nabiximols") :
			nm == "cu_baseline" ? 28.0 :
			startswith(nm, "group:week") ? Float64(group == "nabiximols" && nm == "group:week$week") :
			startswith(nm, "week") ? Float64(nm == "week$week") : error(nm)
		end
	end
	# linear predictor for a new participant without the varying intercept
	eta_new(post, names, group, week) = post.b_Intercept .+ draws_of(post, "b", length(names)) * new_x(names, group, week)
	# expected cu (epistemic uncertainty only) and predicted cu (with a new varying intercept and the beta-binomial)
	epred_new(post, names, group, week; trials = 28) = trials .* logistic.(eta_new(post, names, group, week))
	# a new participant's varying intercept, one per draw, shared by the two counterfactual groups
	new_intercepts(post; rng = Xoshiro(1)) = post[:, "sd_id.1"] .* randn(rng, nrow(post))
	function pred_new(post, names, group, week, u; trials = 28, rng = Xoshiro(1))
		mu = logistic.(eta_new(post, names, group, week) .+ u)
		[rand(rng, BetaBinomial(trials, m * phi, (1 - m) * phi)) for (m, phi) in zip(mu, post[:, "phi.1"])]
	end
end;

# ╔═╡ e6986ed9-7661-45ff-8b2e-70070a6901c5
md"
### Normal model for the 4-week counts

`cu ~ group*week + cu_baseline + (1 | id)` with a normal data model and the same priors.
"

# ╔═╡ 7a8b8921-f34a-4ecc-929c-ff46890efccc
begin
	data_n2b = cu_data(cu_df_b, d2b.X; family = 1, prior_sd_scale = brms_scale(cu_df_b.cu))
	fit_n2b = fit_cu(data_n2b)
	loo_n2b = loo_reloo(fit_n2b, data_n2b)
	loo_bb2b = loo_reloo(fit_bb2b, data_bb2b)
	loo_compare(["fit_betabinomial2b" => loo_bb2b.loos, "fit_normal2b" => loo_n2b.loos])
end

# ╔═╡ 4fdc9125-d223-441f-8408-9e05077c7df0
md"
The book: fit_normal2b ``-269.4`` (se 23.6). The normal model is also miscalibrated:
"

# ╔═╡ ea12d8e7-b8c9-481a-a8c5-0319e2fae02b
let f = Figure(; size = (1000, 400))
	w = psis_weights(draws_of(fit_n2b, "log_lik", N_b))[1]
	pit_ecdf!(Axis(f[1, 1]; title = "fit_normal2b, LOO-PIT", xlabel = "LOO-PIT", ylabel = "ECDF", aspect = 1),
		[sum(w[:, i] .* (draws_of(fit_n2b, "y_rep", N_b)[:, i] .<= cu_df_b.cu[i])) for i in 1:N_b])
	pit_ecdf!(Axis(f[1, 2]; title = "fit_normal2b, marginal posterior PIT", xlabel = "Marginal posterior PIT", ylabel = "ECDF", aspect = 1),
		marginal_pit(cu_df_b.cu, draws_of(fit_n2b, "y_rep", N_b)))
	f
end

# ╔═╡ 162a7615-d27a-4db7-be76-63a35ef9c65c
md"
### Models for the total over 12 weeks

Closer to the published analysis: the total cu over weeks 1-12, `cu_total ~ group + cu_baseline`, without week and without varying intercepts (the site factor of the paper is not available).
"

# ╔═╡ 398f30c1-d2b8-4eca-9493-4aa9564c3fea
begin
	cu_df_c = combine(groupby(cu_df_b, [:id, :group, :cu_baseline]), :cu => sum => :cu_total, :cu => (c -> 28 * length(c)) => :set_total)
	d2c = design(cu_df_c; weeks = Int[], extra = ["cu_baseline"])
	data_n2c = cu_data(cu_df_c, d2c.X; y = cu_df_c.cu_total, trials = cu_df_c.set_total, family = 1, varying = 0)
	data_bb2c = cu_data(cu_df_c, d2c.X; y = cu_df_c.cu_total, trials = cu_df_c.set_total, family = 3, varying = 0)
	fit_n2c, fit_bb2c = fit_cu(data_n2c), fit_cu(data_bb2c)
	loo_n2c, loo_bb2c = loo_reloo(fit_n2c, data_n2c), loo_reloo(fit_bb2c, data_bb2c)
	(participants = nrow(cu_df_c), comparison = loo_compare(["fit_betabinomial2c" => loo_bb2c.loos, "fit_normal2c" => loo_n2c.loos]))
end

# ╔═╡ 0cf46dd0-a653-4784-a14c-d4a4531018a7
md"
The book: fit_normal2c ``-152.9`` (se 17.1). The models for the 12-week totals cannot be compared with those for the 4-week counts with LOO-CV, as the targets differ.

#### Figure 18.12: the expected difference in cu, nabiximols - placebo, for weeks 9-12 (4-week models) or weeks 1-12 (total models), for a new participant with cu_baseline = 28.
"

# ╔═╡ a2700bbb-3f57-4984-8282-45645b6e7b74
begin
	effects = [
		"beta-binomial model\nweeks 9-12" => epred_new(fit_bb2b, d2b.names, "nabiximols", 12) .- epred_new(fit_bb2b, d2b.names, "placebo", 12),
		"normal model\nweeks 9-12" => eta_new(fit_n2b, d2b.names, "nabiximols", 12) .- eta_new(fit_n2b, d2b.names, "placebo", 12),
		"beta-binomial model\nweeks 1-12" => epred_new(fit_bb2c, d2c.names, "nabiximols", 0; trials = 84) .- epred_new(fit_bb2c, d2c.names, "placebo", 0; trials = 84),
		"normal model\nweeks 1-12" => eta_new(fit_n2c, d2c.names, "nabiximols", 0) .- eta_new(fit_n2c, d2c.names, "placebo", 0)]
	let f = Figure(; size = (800, 450))
		ax = Axis(f[1, 1]; xlabel = "Difference in expected cu given placebo vs nabiximols", yticks = (1:4, first.(effects)))
		for (k, (_, d)) in enumerate(effects)
			kd = kde(d)
			band!(ax, kd.x, fill(k, length(kd.x)), k .+ 0.8 .* kd.density ./ maximum(kd.density); color = (:steelblue, 0.7))
			rangebars!(ax, [k], [quantile(d, 0.05)], [quantile(d, 0.95)]; direction = :x, color = :black)
		end
		vlines!(ax, 0; color = (:red, 0.4), linewidth = 2)
		f
	end
end

# ╔═╡ f7bda205-7cfc-4158-9cf7-a8644bf8c840
DataFrame([(model = replace(m, "\n" => ", "), mean = mean(d), q05 = quantile(d, 0.05), q95 = quantile(d, 0.95), p_negative = mean(d .< 0)) for (m, d) in effects])

# ╔═╡ e0d4a8b2-11f2-4d41-a2be-9f456ec34170
md"
The normal models underestimate the size of the effect and have narrower posteriors. For weeks 9-12 the conclusion that nabiximols helps is the same with both data models; for the 12-week totals the normal model is much less certain. The beta-binomial models predict much better and match the data, so the normal models can be dropped; focusing on the last four weeks gives a sharper posterior, plausible as the effect seems to grow over time.

### Comparing predictive performance with and without the treatment

`cu ~ week + cu_baseline + (1 | id)`, with an ``\text{normal}(0, 9)`` prior on the intercept:
"

# ╔═╡ 74019f7d-0f86-48d6-94ba-3cc8d316985b
begin
	d3b = design(cu_df_b; group = false, extra = ["cu_baseline"])
	data_bb3b = cu_data(cu_df_b, d3b.X; prior_int_sd = 9.0)
	fit_bb3b = fit_cu(data_bb3b)
	loo_bb3b = loo_reloo(fit_bb3b, data_bb3b)
	loo_compare(["fit_betabinomial3b" => loo_bb3b.loos, "fit_betabinomial2b" => loo_bb2b.loos])
end

# ╔═╡ 802b0d76-db2a-4c92-95c5-a1ee1a945226
md"
The book: fit_betabinomial2b ``-0.9`` (se 2.3) relative to the model without treatment; here about ``-3`` (se 2.8), with refits for the about 25 observations with high Pareto ``k`` in each model where the book uses moment matching. Either way the difference in the log score is small and uncertain: the effect is not far from zero compared with the large aleatoric uncertainty of a new 4-week count, and the wide, U-shaped predictive distributions make the log score insensitive.

The absolute error of the LOO predictive means can drop the aleatoric part: the expected count without the varying intercept, ``28\, \text{logit}^{-1}(\eta)``, weighted with the PSIS-LOO weights.
"

# ╔═╡ cd2faf91-33c6-4bd8-9aa1-0e3be385a95a
begin
	function loo_abs_error(post, d, df)
		epred = 28 .* logistic.(post.b_Intercept .+ draws_of(post, "b", length(d.names)) * d.X')
		w = psis_weights(draws_of(post, "log_lik", nrow(df)))[1]
		abs.(df.cu .- vec(sum(w .* epred; dims = 1)))
	end
	ae2 = loo_abs_error(fit_bb2b, d2b, cu_df_b)
	ae3 = loo_abs_error(fit_bb3b, d3b, cu_df_b)
	(mae_with_group = mean(ae2), mae_without_group = mean(ae3),
	 p_smaller_error_with_group = cdf(Normal(mean(ae2 .- ae3), std(ae2 .- ae3) / sqrt(N_b)), 0))
end

# ╔═╡ d4412c74-3029-49f7-8894-ee0b9b8125cd
md"
The book: 95% probability that the LOO predictive absolute error is smaller with the treatment group in the model. Without the aleatoric part, the predictive benefit of the treatment variable shows. (The book also computes a Bayes factor of 0.5 with bridge sampling; that is not done here.)
"

# ╔═╡ Cell order:
# ╠═f65a78f7-98bc-4087-afdf-b99fc07661be
# ╠═edf74435-d207-4bfb-bcba-b1ef5fee70b0
# ╠═634fe3a3-0f73-4f37-bf6b-e89ca6100bec
# ╟─fdab3b1b-7c82-4390-b246-cf3e82699ca8
# ╟─f158520c-0890-4260-8ebb-97bdafc1bce7
# ╠═84ddbd38-47d5-4fa4-92c9-99399894a4e3
# ╟─83f11106-f78c-4bde-9bdf-458565f95318
# ╠═98c74223-1c89-4cd5-8d10-799b49902408
# ╟─a560e763-5525-484f-b718-cac92ea31bd3
# ╠═00f899ba-5398-40b3-9cf9-ae8ada6263b8
# ╠═55da99c2-0397-456c-bc8e-21ce834f98a9
# ╠═cc5daf6d-3c86-4309-8979-eb1a905d3cf5
# ╠═d7560fd7-99a0-438e-828b-f7ed388f5351
# ╠═d121de5a-099f-40d7-8d62-2484448c9bf5
# ╟─e6986ed9-7661-45ff-8b2e-70070a6901c5
# ╠═7a8b8921-f34a-4ecc-929c-ff46890efccc
# ╟─4fdc9125-d223-441f-8408-9e05077c7df0
# ╠═ea12d8e7-b8c9-481a-a8c5-0319e2fae02b
# ╟─162a7615-d27a-4db7-be76-63a35ef9c65c
# ╠═398f30c1-d2b8-4eca-9493-4aa9564c3fea
# ╟─0cf46dd0-a653-4784-a14c-d4a4531018a7
# ╠═a2700bbb-3f57-4984-8282-45645b6e7b74
# ╠═f7bda205-7cfc-4158-9cf7-a8644bf8c840
# ╟─e0d4a8b2-11f2-4d41-a2be-9f456ec34170
# ╠═74019f7d-0f86-48d6-94ba-3cc8d316985b
# ╟─802b0d76-db2a-4c92-95c5-a1ee1a945226
# ╠═cd2faf91-33c6-4bd8-9aa1-0e3be385a95a
# ╟─d4412c74-3029-49f7-8894-ee0b9b8125cd
