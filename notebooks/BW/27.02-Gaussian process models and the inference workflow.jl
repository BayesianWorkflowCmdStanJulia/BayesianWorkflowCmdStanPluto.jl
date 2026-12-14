### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ af069a1b-7bed-415e-99fd-393c67709877
using Pkg

# ╔═╡ c30073dc-7b7e-4309-ba4f-9418ac671c80
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 629f6b9d-b5c3-4337-a3fb-fe474921867f
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ e2ab8fa4-1cb4-4a72-a40e-ac2aaf992216
md" ## Chapter 27.3-27.4 - Model building, time-series decomposition for birthdays: Gaussian processes and the inference workflow."

# ╔═╡ 15af1322-ff40-4d0d-883f-25c057f154d2
md" ##### Set page layout for notebook."

# ╔═╡ 56d953cc-bd3e-48a5-a2cf-10a360a7571f
notebook_layout()

# ╔═╡ 4a9a2645-2270-457f-a2a5-cba5fdb77512
md"""
Gaussian processes with Hilbert space basis function approximations model the slow trend and the yearly pattern. Model 1 is fitted with optimization, the Laplace approximation, short MCMC runs, and Pathfinder; Pathfinder initializes the short MCMC runs of models 2-4. The Stan programs are the book's (`gpbf*.stan`), with `gpbasisfun_functions.stan` inlined instead of `#include`d.
"""

# ╔═╡ e4e38ea3-fe36-412e-946c-5f22495c5867
begin
	births = CSV.read(bw_datadir("birthdays", "births_usa_1969.csv"), DataFrame)
	births.relative = births.births ./ mean(births.births) .* 100     # relative number of births (%)
	births.t = 1969 .+ (births.id .- 0.5) ./ 365.25                   # time in years, for plotting
	y_births = log.(births.relative)
	ysd = std(y_births)
	xsd = std(births.id)
	# floating special days (as in the book's code)
	memorial_days = findall((births.month .== 5) .& (births.day_of_week .== 1) .& (births.day .>= 25))
	labor_days = let d = findall((births.month .== 9) .& (births.day_of_week .== 1) .& (births.day .<= 7)); [d; d .+ 1] end
	thanksgiving_days = let d = findall((births.month .== 11) .& (births.day_of_week .== 4) .& (22 .<= births.day .<= 28)); [d; d .+ 1] end
	(days = nrow(births), years = extrema(births.year), mean_births_per_day = round(mean(births.births)))
end

# ╔═╡ 916e8a99-4fc4-488f-8216-63006d5f1e5e
begin
	weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
	# day_of_year2: 1 March = 61 every year (day 60 is 29 February)
	month_starts = [1, 32, 61, 92, 122, 153, 183, 214, 245, 275, 306, 336]
	month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
	doy_axis(f; kw...) = Axis(f; xticks = (month_starts, month_names), xlabel = "Day of year", kw...)
	dow_axis(f; kw...) = Axis(f; xticks = (1:7, weekdays), xlabel = "Day of week", kw...)
	special_days = [(1, "New year"), (45, "Valentine's day"), (60, "Leap day"), (92, "April 1st"),
		(186, "Independence day"), (305, "Halloween"), (360, "Christmas")]
	thirteenths = month_starts .+ 12
end;

# ╔═╡ 8afca1a8-e02c-4dce-b487-c8b1c834f567
begin
	data_1 = (x = Float64.(births.id), y = y_births, N = nrow(births), c_f1 = 1.5, M_f1 = 20)
	data_2 = merge(data_1, (J_f2 = 20,))
	data_3 = merge(data_2, (day_of_week = births.day_of_week,))
	data_4 = merge(data_3, (c_g3 = 1.5, M_g3 = 5))
	data_6 = merge(data_3, (day_of_year = births.day_of_year2,))
	data_7 = merge(data_6, (; memorial_days, labor_days, thanksgiving_days))
	data_8 = merge(data_7, (c_g3 = 1.5, M_g3 = 5))
	data_5 = merge(data_4, (day_of_year = births.day_of_year2, scale_global = 0.1))
	data_8rhs = merge(data_8, (scale_global = 0.1,))
end;

# ╔═╡ 4cae4d58-2a00-4d7c-b294-ad41aefa3fa2
begin
	# the book's Pathfinder settings: 10 paths, 40 draws per path, 400 draws, no resampling
	pathfinder(m, data; history_size = 50) = stan(m, Pathfinder(; num_paths = 10, num_draws = 40, num_psis_draws = 400,
		history_size, max_lbfgs_iters = 100, psis_resample = false); data, seed = 1, init = 0.1)
	pathfinder_k(pth) = (d = DataFrame(pth); importance_weights(d.lp__ .- d.lp_approx__)[2])
	# short MCMC: 100 warmup and 100 sampling iterations in each of 4 chains
	short_mcmc(m, data, init; seed = 1) = stan(m, Sample(; num_warmup = 100, num_samples = 100); data, seed, init)
	gsummary(fit, vars) = filter(r -> r.name in vars, fit_summary(fit))[:, [:name, :Mean, :StdDev, :R_hat, :ESS_bulk]]
	hyper(fit) = filter(r -> startswith(r.name, "sigma") || startswith(r.name, "lengthscale") || startswith(r.name, "nu"),
		fit_summary(fit))[:, [:name, :Mean, :StdDev, :R_hat, :ESS_bulk]]
	colmeans(post, v, n) = [mean(post[:, "$v.$i"]) for i in 1:n]
	function runs(fit)
		d = sampler_diagnostics(fit)
		(divergent = sum(d.divergent), treedepth_hits = sum(d.treedepth_hits), draws = d.num_draws)
	end
	elpd(post) = psisloo(Matrix(post[:, filter(startswith("log_lik."), names(post))]))
	function data_and_fit(post; title = "", v = "f")
		f = Figure(; size = (1000, 350))
		ax = Axis(f[1, 1]; title, xlabel = "Date", ylabel = "Relative number of births")
		scatter!(ax, births.t, births.relative; color = (:black, 0.3), markersize = 2)
		lines!(ax, births.t, exp.(colmeans(post, v, nrow(births))); color = :steelblue, linewidth = 2)
		f
	end
end;

# ╔═╡ a308d02e-20c9-4818-84b3-745031b37fa7
md"
### Model 1: slow trend.

``f(t) = \text{intercept} + f_1(t)``, with ``f_1`` a Gaussian process with exponentiated quadratic covariance, approximated with ``m_1 = 20`` basis functions. Time and log(births) are standardized inside the program.
"

# ╔═╡ 42905de8-334f-445e-8f7e-b2159b781e7a
stan_gpbf1 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
}
parameters {
  real intercept;               // 
  vector[M_f1] beta_f1;         // the basis functions coefficients
  real<lower=0> lengthscale_f1; // lengthscale of f1
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  // priors
  intercept ~ normal(0, 1);
  beta_f1 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  sigma_f1 ~ normal(0, .5);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f1, intercept, diagSPD_f1 .* beta_f1, sigma); 
}
generated quantities {
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    // function scaled back to original scale
    f = (intercept + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ add1d1e1-352c-4149-9242-c0f489b2ee55
begin
	m_1 = StanModel("gpbf1", stan_gpbf1)
	pars_1 = ["intercept", "sigma_f1", "lengthscale_f1", "sigma"]
	opt_1 = stan(m_1, Optimize(; algorithm = :bfgs, jacobian = true); data = data_1, init = 0.0, seed = 1)
	mode_1 = DataFrame(opt_1)
	NamedTuple(Symbol(p) => round(mode_1[end, p]; digits = 3) for p in pars_1)
end

# ╔═╡ d0005294-738e-4cf4-b460-804bee4e36c1
md"
Book: intercept -0.06, ``\sigma_{f_1}`` 1.1, length scale 0.18 and ``\sigma`` 0.8. ``\sigma^2_{f_1} + \sigma^2 > 1`` for standardized data: the mode is not a perfect summary. The length scale is about ``0.18 \cdot`` sd(day) days:
"

# ╔═╡ 6fd783ac-d496-479a-a1f5-9def13ecac5d
(lengthscale_days = round(mode_1[end, "lengthscale_f1"] * xsd),)

# ╔═╡ 3e47f2b3-fb2e-4963-8b27-01d6dd5dea6a
data_and_fit(mode_1; title = "Optimization, model 1")

# ╔═╡ 388be9ec-daa5-4954-a5de-0cac82a23178
md"
Figure 27.8. The Laplace approximation at this mode (400 draws), and the Pareto ``\hat{k}`` of the ratios ``p/q``:
"

# ╔═╡ 24152710-41db-4265-acec-f87139dce05c
begin
	lap_1 = DataFrame(stan(m_1, CmdStan.Laplace(; mode = opt_1, draws = 400); data = data_1, seed = 1))
	(summary = DataFrame(name = pars_1, mean = [mean(lap_1[:, p]) for p in pars_1], sd = [std(lap_1[:, p]) for p in pars_1],
		q5 = [quantile(lap_1[:, p], 0.05) for p in pars_1], q95 = [quantile(lap_1[:, p], 0.95) for p in pars_1]),
	 pareto_k = importance_weights(lap_1.log_p__ .- lap_1.log_q__)[2])
end

# ╔═╡ 44827811-0e4a-4094-935c-ef9ad4f628c7
md"
Book: ``\hat{k}`` 1.0. Above 0.7, importance sampling cannot correct the normal approximation.

#### Short MCMC runs.

With the default initial values (uniform(-2, 2) on the unconstrained scale), some chains may get stuck in a mode with a large length scale and a large residual sd, \"depending on the random seed and luck\". Four seeds:
"

# ╔═╡ 30560df1-16c8-4416-b0fc-f5bca2dbb907
short_1 = [let fit = short_mcmc(m_1, data_1, nothing; seed)
		s = gsummary(fit, pars_1)
		(seed = seed, max_rhat = round(maximum(s.R_hat); digits = 2), sigma_f1 = round(s.Mean[s.name .== "sigma_f1"][1]; digits = 2),
			sigma = round(s.Mean[s.name .== "sigma"][1]; digits = 3), fit = fit)
	end for seed in 1:4];

# ╔═╡ 0257f229-b95b-4476-87ac-5a5d0f07fb8f
DataFrame([(; r.seed, r.max_rhat, r.sigma_f1, r.sigma) for r in short_1])

# ╔═╡ 5347d350-0f72-4ec0-9b74-eadc4cf6c835
let
	r = short_1[argmax([r.max_rhat for r in short_1])]
	d = DataFrame(r.fit)
	f = Figure(; size = (1000, 500))
	for (i, p) in enumerate(pars_1)
		ax = Axis(f[(i - 1) ÷ 2 + 1, (i - 1) % 2 + 1]; title = p, xlabel = i > 2 ? "Draw" : "")
		for c in 1:4
			lines!(ax, d[d.chain .== c, p]; label = "chain $c")
		end
		i == 2 && axislegend(ax; position = :rt)
	end
	Label(f[0, 1:2], "Seed $(r.seed)"; font = :bold)
	f
end

# ╔═╡ 7ca16701-bb11-49ec-b8d9-03164b25d138
md"
Figure 27.9: trace plots for the seed with the largest ``\hat{R}``. If all four seeds mix well, the plot shows well-mixed chains.

#### Pathfinder.

10 paths, 40 draws per path, 400 draws without resampling, `history_size` 50 and at most 100 L-BFGS iterations (the book's model-1 run uses `history_size` 100 with resampling):
"

# ╔═╡ ba148cf6-0260-4ddb-b602-b94a354e00ae
begin
	pth_1 = pathfinder(m_1, data_1)
	pd_1 = DataFrame(pth_1)
	(pareto_k = pathfinder_k(pth_1), distinct_draws = length(unique(pd_1.lp__)),
		summary = DataFrame(name = pars_1, mean = [mean(pd_1[:, p]) for p in pars_1], sd = [std(pd_1[:, p]) for p in pars_1]))
end

# ╔═╡ 7b16660d-fa53-4b6c-a3bf-138975db1139
md"
Book: ``\hat{k}`` 0.94; means 0.05, 0.92, 0.22 and 0.81. Short MCMC runs initialized from the Pathfinder draws:
"

# ╔═╡ c87cb445-e386-4672-ac80-9600675d796b
begin
	fit_1 = short_mcmc(m_1, data_1, pth_1)
	post_1 = posterior_df(fit_1)
	(summary = gsummary(fit_1, pars_1), runs = runs(fit_1),
		lengthscale_days = round(mean(post_1.lengthscale_f1) * xsd), sigma2_sum = round(mean(post_1.sigma_f1)^2 + mean(post_1.sigma)^2; digits = 2))
end

# ╔═╡ ebcd2724-ee4f-4bfb-b88a-ed1f56f2f88f
md"
Book: ``\sigma_{f_1}`` 0.58, length scale 0.23 (about 485 days), ``\sigma`` 0.81, and ``\sigma_{f_1}^2 + \sigma^2 \approx 1``.
"

# ╔═╡ 2c913386-366c-4e6e-bf48-57865c428374
data_and_fit(post_1; title = "Short MCMC, model 1")

# ╔═╡ 8a6e6313-6a28-431b-a63b-5de66afedd93
md"Figure 27.10."

# ╔═╡ 072797b3-e36e-46bf-b2f0-fc7c8c8f51f7
let
	pars = filter(c -> !(startswith(c, "f.") || startswith(c, "log_lik.") || c in ("chain", "draw", "lp__", "lp_approx__", "path__")), names(pd_1))
	f = Figure(; size = (900, 420))
	for (i, (stat, name)) in enumerate([(mean, "mean"), (std, "sd")])
		ax = Axis(f[1, i]; title = name, xlabel = "MCMC", ylabel = "Pathfinder")
		x, y = [stat(post_1[:, p]) for p in pars], [stat(pd_1[:, p]) for p in pars]
		ablines!(ax, 0, 1; color = :grey)
		scatter!(ax, x, y; color = :black)
	end
	f
end

# ╔═╡ 57c3d614-a962-43f5-aaf6-c21e9dad98f9
md"
Figure 27.11: Pathfinder versus MCMC means and sds of all parameters. Pathfinder underestimates some sds, but it is good enough for initialization.

The intercept is strongly correlated with the first basis function; the book drops it from the later models (`gpbf1b.stan`, the same model without the intercept):
"

# ╔═╡ c5d21f3e-3ffc-4116-89b2-cb7662c2c874
stan_gpbf1b = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients
  real<lower=0> lengthscale_f1; // lengthscale of f1
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  // priors
  beta_f1 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f1, 0.0, diagSPD_f1 .* beta_f1, sigma); 
}
generated quantities {
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    // function scaled back to original scale
    f = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 7231cbc3-c9c3-4c19-b69b-9d641ea97c71
begin
	m_1b = StanModel("gpbf1b", stan_gpbf1b)
	t_1 = @elapsed short_mcmc(m_1, data_1, pth_1)
	pth_1b = pathfinder(m_1b, data_1)
	t_1b = @elapsed fit_1b = short_mcmc(m_1b, data_1, pth_1b)
	(seconds_with_intercept = round(t_1; digits = 1), seconds_without = round(t_1b; digits = 1), hyper = hyper(fit_1b))
end

# ╔═╡ 98da0cca-fc26-4c69-83c2-2a51e8b933b9
md"
### Model 2: slow trend and yearly seasonal pattern.

``f_2`` is a periodic Gaussian process with period 365.25 days (20 basis-function pairs):
"

# ╔═╡ e0698005-d6ca-4b3c-b6d0-396382b0e351
stan_gpbf2 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Concatenated basis functions
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma ~ normal(0, .5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     0.0,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma); 
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[N] log_lik;
  {
    // spectral densities for f1
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 11679594-5710-47b8-b039-7da1ef9c8868
begin
	m_2 = StanModel("gpbf2", stan_gpbf2)
	pth_2 = pathfinder(m_2, data_2)
	fit_2 = short_mcmc(m_2, data_2, pth_2)
	post_2 = posterior_df(fit_2)
	(hyper = hyper(fit_2), runs = runs(fit_2), periodic_lengthscale_days = round(mean(post_2.lengthscale_f2) * 365.25),
		variance_f1 = round(mean(post_2.sigma_f1)^2; digits = 2), variance_f2 = round(mean(post_2.sigma_f2)^2; digits = 2))
end

# ╔═╡ 1083917f-7947-4faa-bf9f-dc2dd3edc75c
md"
Book: periodic length scale about 91 days; the slow trend and the yearly component explain about 36% and 8% of the variance.
"

# ╔═╡ 25da9bbb-5680-423a-b021-ad1350e1c22c
data_and_fit(post_2; title = "Short MCMC, model 2")

# ╔═╡ 39091728-52e1-4fbf-8436-0b99283d864c
md"Figure 27.12."

# ╔═╡ 4ef86ebc-490a-4173-9560-0a0240e6843f
md"
### Model 3: day-of-week effects.

``\beta_{\text{day of week}}``, with Monday as the reference:
"

# ╔═╡ a7eeea02-59ab-45f4-b549-a189eecd61ae
stan_gpbf3 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array [N] int day_of_week;  // 
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Concatenated basis functions
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1 and f2
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  // day of week effect with Monday effect set to 0
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] intercept = 0.0 + f_day_of_week[day_of_week];
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f;
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1 and f2
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    // day of week effect with Monday effect set to 0
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] intercept = 0.0 + f_day_of_week_n[day_of_week];
    // functions scaled back to original scale
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + (intercept-0.0)*ysd + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 3c3b39ec-29cd-4126-b41b-078493a6cd32
begin
	m_3 = StanModel("gpbf3", stan_gpbf3)
	pth_3 = pathfinder(m_3, data_3)
	fit_3 = short_mcmc(m_3, data_3, pth_3)
	post_3 = posterior_df(fit_3)
	(summary = filter(r -> startswith(r.name, "sigma") || startswith(r.name, "lengthscale") || startswith(r.name, "beta_f3"),
		fit_summary(fit_3))[:, [:name, :Mean, :StdDev, :R_hat, :ESS_bulk]], runs = runs(fit_3),
	 explained = round(1 - mean(post_3.sigma)^2; digits = 2))
end

# ╔═╡ 093b243e-7323-4a7b-afac-0f9833f63379
md"
Book: ``\beta_{f_3}`` 0.35, 0.13, 0.04, 0.17, -1.1, -1.5 (Tuesday to Sunday, on the standardized scale), ``\sigma`` 0.33, and 89% of the variance explained.
"

# ╔═╡ c93c5a0b-67e0-4963-a61d-c8a528710035
let
	N = nrow(births)
	ymean = mean(y_births)
	f = Figure(; size = (1000, 650))
	ax = Axis(f[1, 1:2]; xlabel = "Date", ylabel = "Relative number of births", title = "Long-term trend")
	scatter!(ax, births.t, births.relative; color = (:black, 0.3), markersize = 2)
	lines!(ax, births.t, exp.(colmeans(post_3, "f1", N) .+ ymean); color = :steelblue, linewidth = 2)
	ax2 = Axis(f[2, 1]; xticks = (1:7, weekdays), ylabel = "Relative number of births", title = "Day of week")
	a = combine(groupby(births, :day_of_week), :relative => mean => :m)
	scatter!(ax2, a.day_of_week, a.m; color = :black)
	dw = colmeans(post_3, "f_day_of_week", 7)
	scatterlines!(ax2, 1:7, 100 .* exp.(dw .- mean(dw)); color = :steelblue)
	ax3 = doy_axis(f[2, 2]; ylabel = "Relative number of births", title = "Day of year")
	b = combine(groupby(births, :day_of_year2), :relative => mean => :m)
	scatter!(ax3, b.day_of_year2, b.m; color = :black, markersize = 4)
	f2 = colmeans(post_3, "f2", N)
	f2d = [mean(f2[births.day_of_year2 .== d]) for d in 1:366]
	lines!(ax3, 1:366, 100 .* exp.(f2d); color = :steelblue, linewidth = 2)
	f
end

# ╔═╡ 94f3f015-66b0-4790-8f99-14d35956d34d
md"
Figure 27.13: the long-term trend ``\exp(f_1(t))``, the day-of-week effects ``\exp(\beta - \bar\beta)``, and the day-of-year averages of ``\exp(f_2(t))``, with the corresponding data averages. The smooth ``f_2`` does not capture the special days.

### Model 4: day-of-week effects varying over time.

``\exp(g_3(t)) \beta_{\text{day of week}}``, with ``g_3`` a slowly varying Gaussian process (5 basis functions):
"

# ╔═╡ 25254210-bfd7-4a65-9810-7a4cb74ae819
stan_gpbf4 = "
functions {
  // gpbasisfun_functions.stan
vector diagSPD_EQ(real alpha, real rho, real L, int M) {
  return alpha * sqrt(sqrt(2*pi()) * rho) * exp(-0.25*(rho*pi()/2/L)^2 * linspaced_vector(M, 1, M)^2);
}
vector diagSPD_Matern32(real alpha, real rho, real L, int M) {
   return 2*alpha * (sqrt(3)/rho)^1.5 * inv((sqrt(3)/rho)^2 + ((pi()/2/L) * linspaced_vector(M, 1, M))^2);
}
vector diagSPD_periodic(real alpha, real rho, int M) {
  real a = 1/rho^2;
  vector[M] q = exp(log(alpha) + 0.5 * (log(2) - a + to_vector(log_modified_bessel_first_kind(linspaced_int_array(M, 1, M), a))));
  return append_row(q,q);
}
matrix PHI(int N, int M, real L, vector x) {
  return sin(diag_post_multiply(rep_matrix(pi()/(2*L) * (x+L), M), linspaced_vector(M, 1, M)))/sqrt(L);
}
matrix PHI_periodic(int N, int M, real w0, vector x) {
  matrix[N,M] mw0x = diag_post_multiply(rep_matrix(w0*x, M), linspaced_vector(M, 1, M));
  return append_col(cos(mw0x), sin(mw0x));
}
}
data {
  int<lower=1> N;      // number of observations
  vector[N] x;         // univariate covariate
  vector[N] y;         // target variable
  array[N] int day_of_week;  // 
        
  real<lower=0> c_f1;  // factor c to determine the boundary value L
  int<lower=1> M_f1;   // number of basis functions for smooth function
  int<lower=1> J_f2;   // number of cos and sin functions for periodic
  real<lower=0> c_g3;  // factor c to determine the boundary value L
  int<lower=1> M_g3;   // number of basis functions for smooth function
}
transformed data {
  // Normalize data
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  vector[N] xn = (x - xmean)/xsd;
  vector[N] yn = (y - ymean)/ysd;
  real xmax = max(x);
  vector[N] x1 = x/xmax;
  // Basis functions for f1
  real L_f1 = c_f1*max(xn);
  matrix[N,M_f1] PHI_f1 = PHI(N, M_f1, L_f1, xn);
  // Basis functions for f2
  real period_year = 365.25/xsd;
  matrix[N,2*J_f2] PHI_f2 = PHI_periodic(N, J_f2, 2*pi()/period_year, xn);
  // Basis functions for g3
  real L_g3= c_g3*max(xn);
  matrix[N,M_g3] PHI_g3 = PHI(N, M_g3, L_g3, xn);
  // Concatenated basis functions for f1 and f2
  matrix[N,M_f1+2*J_f2] PHI_f = append_col(PHI_f1, PHI_f2);
}
parameters {
  vector[M_f1] beta_f1;         // the basis functions coefficients for f1
  vector[2*J_f2] beta_f2;       // the basis functions coefficients for f2
  vector[6] beta_f3;            // day of week effect
  vector[M_g3] beta_g3;         // the basis functions coefficients for g3
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week effect with increasing magnitude (Monday set to 0)
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
  vector[N] intercept = 0.0 + exp(g3).*f_day_of_week[day_of_week];
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  sigma ~ normal(0, 0.5);
  // model
  yn ~ normal_id_glm(PHI_f,
		     intercept,
		     append_row(diagSPD_f1 .* beta_f1, diagSPD_f2 .* beta_f2),
		     sigma);
}
generated quantities {
  vector[N] f1;
  vector[N] f2;
  vector[N] f3;
  vector[N] f;
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] log_lik;
  {
    // spectral densities
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week effect with increasing magnitude (Monday set to 0)
    vector[N] g3 = PHI_g3 * (diagSPD_g3 .* beta_g3);
    // functions scaled back to original scale
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f3 = exp(g3).*f_day_of_week[day_of_week]*ysd;
    f_day_of_week = append_row(0, beta_f3)*ysd;
    f = f1 + f2 + f3 + ymean;
    // log_liks for loo
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ 13e9f51e-2b65-4365-aa30-f862372ec69e
begin
	m_4 = StanModel("gpbf4", stan_gpbf4)
	pth_4 = pathfinder(m_4, data_4)
	fit_4 = short_mcmc(m_4, data_4, pth_4)
	post_4 = posterior_df(fit_4)
	(hyper = hyper(fit_4), runs = runs(fit_4), explained = round(1 - mean(post_4.sigma)^2; digits = 2))
end

# ╔═╡ 583dd6c6-e6f3-46f6-b6f5-57f3455e788e
let
	N = nrow(births)
	f = Figure(; size = (1000, 350))
	ax = Axis(f[1, 1]; xlabel = "Date", ylabel = "exp(g₃(t) - g₃(0))", title = "Changing importance of the day-of-week effects")
	r = colmeans(post_4, "f3", N) ./ colmeans(post_4, "f_day_of_week", 7)[births.day_of_week]
	ok = births.day_of_week .!= 1     # Monday has effect 0
	lines!(ax, births.t[ok], r[ok] ./ r[findfirst(ok)]; color = :steelblue)
	f
end

# ╔═╡ fd0b3585-8a9d-4ebe-a0bb-451d4d340f20
md"
The book does not show this plot; the effect grows over time, and the explained variance increases to 90%.
"

# ╔═╡ a749198a-3a22-430a-8f0e-03d48df98b62
md"
### PSIS-LOO for models 1-4 (short runs, 400 draws).
"

# ╔═╡ a18a5d24-c3c4-4ade-8ee5-5f032bb61d13
loo_compare(["1" => elpd(post_1)[2], "2" => elpd(post_2)[2], "3" => elpd(post_3)[2], "4" => elpd(post_4)[2]])

# ╔═╡ 721dd6b1-38b1-4c4e-99fb-e65fac21218b
md"
Each model improves the predictions by hundreds to thousands of points of elpd. Notebook 27.03 continues with models 5-8.
"

# ╔═╡ Cell order:
# ╠═af069a1b-7bed-415e-99fd-393c67709877
# ╠═c30073dc-7b7e-4309-ba4f-9418ac671c80
# ╠═629f6b9d-b5c3-4337-a3fb-fe474921867f
# ╟─e2ab8fa4-1cb4-4a72-a40e-ac2aaf992216
# ╟─15af1322-ff40-4d0d-883f-25c057f154d2
# ╠═56d953cc-bd3e-48a5-a2cf-10a360a7571f
# ╟─4a9a2645-2270-457f-a2a5-cba5fdb77512
# ╠═e4e38ea3-fe36-412e-946c-5f22495c5867
# ╠═916e8a99-4fc4-488f-8216-63006d5f1e5e
# ╠═8afca1a8-e02c-4dce-b487-c8b1c834f567
# ╠═4cae4d58-2a00-4d7c-b294-ad41aefa3fa2
# ╟─a308d02e-20c9-4818-84b3-745031b37fa7
# ╠═42905de8-334f-445e-8f7e-b2159b781e7a
# ╠═add1d1e1-352c-4149-9242-c0f489b2ee55
# ╟─d0005294-738e-4cf4-b460-804bee4e36c1
# ╠═6fd783ac-d496-479a-a1f5-9def13ecac5d
# ╠═3e47f2b3-fb2e-4963-8b27-01d6dd5dea6a
# ╟─388be9ec-daa5-4954-a5de-0cac82a23178
# ╠═24152710-41db-4265-acec-f87139dce05c
# ╟─44827811-0e4a-4094-935c-ef9ad4f628c7
# ╠═30560df1-16c8-4416-b0fc-f5bca2dbb907
# ╠═0257f229-b95b-4476-87ac-5a5d0f07fb8f
# ╠═5347d350-0f72-4ec0-9b74-eadc4cf6c835
# ╟─7ca16701-bb11-49ec-b8d9-03164b25d138
# ╠═ba148cf6-0260-4ddb-b602-b94a354e00ae
# ╟─7b16660d-fa53-4b6c-a3bf-138975db1139
# ╠═c87cb445-e386-4672-ac80-9600675d796b
# ╟─ebcd2724-ee4f-4bfb-b88a-ed1f56f2f88f
# ╠═2c913386-366c-4e6e-bf48-57865c428374
# ╟─8a6e6313-6a28-431b-a63b-5de66afedd93
# ╠═072797b3-e36e-46bf-b2f0-fc7c8c8f51f7
# ╟─57c3d614-a962-43f5-aaf6-c21e9dad98f9
# ╠═c5d21f3e-3ffc-4116-89b2-cb7662c2c874
# ╠═7231cbc3-c9c3-4c19-b69b-9d641ea97c71
# ╟─98da0cca-fc26-4c69-83c2-2a51e8b933b9
# ╠═e0698005-d6ca-4b3c-b6d0-396382b0e351
# ╠═11679594-5710-47b8-b039-7da1ef9c8868
# ╟─1083917f-7947-4faa-bf9f-dc2dd3edc75c
# ╠═25da9bbb-5680-423a-b021-ad1350e1c22c
# ╟─39091728-52e1-4fbf-8436-0b99283d864c
# ╟─4ef86ebc-490a-4173-9560-0a0240e6843f
# ╠═a7eeea02-59ab-45f4-b549-a189eecd61ae
# ╠═3c3b39ec-29cd-4126-b41b-078493a6cd32
# ╟─093b243e-7323-4a7b-afac-0f9833f63379
# ╠═c93c5a0b-67e0-4963-a61d-c8a528710035
# ╟─94f3f015-66b0-4790-8f99-14d35956d34d
# ╠═25254210-bfd7-4a65-9810-7a4cb74ae819
# ╠═13e9f51e-2b65-4365-aa30-f862372ec69e
# ╠═583dd6c6-e6f3-46f6-b6f5-57f3455e788e
# ╟─fd0b3585-8a9d-4ebe-a0bb-451d4d340f20
# ╟─a749198a-3a22-430a-8f0e-03d48df98b62
# ╠═a18a5d24-c3c4-4ade-8ee5-5f032bb61d13
# ╟─721dd6b1-38b1-4c4e-99fb-e65fac21218b
