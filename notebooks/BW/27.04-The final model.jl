### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ a7ca8a5d-0357-47df-843d-7a2b2e6dba59
using Pkg

# ╔═╡ 8a8c0ba6-6bbb-4128-95e5-485abbeac7a3
Pkg.activate(expanduser("~/.julia/dev/BayesianWorkflowCmdStanPluto"))

# ╔═╡ 043206d7-00ba-4472-9c92-371127e0547f
begin
	# Graphics related packages
	using CairoMakie

	# Stan, through CmdStan.jl
	using CmdStan

	# Support functions and data
	using BayesianWorkflowCmdStanPlutoSupport
end

# ╔═╡ 284997d0-e6b8-40ba-8c45-24728b5663a6
md" ## Chapter 27.4 - Model building, time-series decomposition for birthdays: the final model."

# ╔═╡ e33ddd87-d3f1-488a-bd3f-906fc2018d1f
md" ##### Set page layout for notebook."

# ╔═╡ 7df02bfd-2570-4695-8dd6-5b8dbeab9e66
notebook_layout()

# ╔═╡ c2315022-5eda-415e-8a49-f639500570db
md"""
Model 8 with the Student-t prior for the day-of-year effects, fitted with longer chains (500 warmup and 1000 sampling iterations per chain, `adapt_delta` 0.95), initialized from a short run, as in the book's code.
"""

# ╔═╡ 2f43975e-0acb-4cb8-8301-6ec1ad4421df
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

# ╔═╡ 8f3740da-cde6-4149-8be6-2b629c4d8984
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

# ╔═╡ af4507db-31d9-4f20-a27c-4a89a5af123d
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

# ╔═╡ c0c9856a-6334-417e-9446-709d34fe399a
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

# ╔═╡ c3a0a00e-0d08-4ef7-bc8e-14835eee6bd4
stan_gpbf8tnu = "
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
  array[N] int day_of_year;  // 
  array[20] int memorial_days;
  array[40] int labor_days;
  array[40] int thanksgiving_days;
        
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
  vector[366] beta_f4;          // day of year effect
  vector[3] beta_f5;            // floating special days effects
  real<lower=0> lengthscale_f1; //
  real<lower=0> lengthscale_f2; //
  real<lower=0> lengthscale_g3; //
  real<lower=0> sigma_f1;       // scale of f1
  real<lower=0> sigma_f2;       // scale of f2
  real<lower=0> sigma_g3;       // scale of g3
  real<lower=0> sigma_f4;       // scale of day of year effect
  real<lower=0> nu_f4;
  real<lower=0> sigma;          // residual scale
}
model {
  // spectral densities for f1, f2, and g3
  vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
  vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
  vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
  // day of week and day of year effects
  vector[7] f_day_of_week = append_row(0, beta_f3);
  vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
  vector[N] intercept = eg3.*f_day_of_week[day_of_week] + beta_f4[day_of_year];
  // these floating days overrule day_of_week and day_of_year
  intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
  intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
  intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
  intercept += 0.0;
  // priors
  beta_f1 ~ normal(0, 1);
  beta_f2 ~ normal(0, 1);
  beta_f3 ~ normal(0, 1);
  beta_g3 ~ normal(0, 1);
  beta_f4 ~ student_t(nu_f4, 0, sigma_f4);
  beta_f5 ~ normal(0, 1);
  lengthscale_f1 ~ lognormal(log(700/xsd), 1);
  lengthscale_f2 ~ normal(0, .1);
  lengthscale_g3 ~ lognormal(log(7000/xsd), 1);
  sigma_f1 ~ normal(0, 1);
  sigma_f2 ~ normal(0, 1);
  sigma_g3 ~ normal(0, 0.1);
  sigma_f4 ~ normal(0, 0.1);
  nu_f4 ~ gamma(2, 0.1);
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
  vector[7] f_day_of_week;
  vector[N] log_lik;
  {
    // spectral densities for f1, f2, and g3
    vector[M_f1] diagSPD_f1 = diagSPD_EQ(sigma_f1, lengthscale_f1, L_f1, M_f1);
    vector[2*J_f2] diagSPD_f2 = diagSPD_periodic(sigma_f2, lengthscale_f2, J_f2);
    vector[M_g3] diagSPD_g3 = diagSPD_EQ(sigma_g3, lengthscale_g3, L_g3, M_g3);
    // day of week and day of year effects
    vector[7] f_day_of_week_n = append_row(0, beta_f3);
    vector[N] eg3 = exp(PHI_g3 * (diagSPD_g3 .* beta_g3));
    vector[N] intercept = eg3.*f_day_of_week_n[day_of_week] + beta_f4[day_of_year];
    // these floating days overrule day_of_week and day_of_year
    intercept[memorial_days] = rep_vector(beta_f5[1], size(memorial_days));
    intercept[labor_days] = rep_vector(beta_f5[2], size(labor_days));
    intercept[thanksgiving_days] = rep_vector(beta_f5[3], size(thanksgiving_days));
    // functions scaled back to original scale
    f3 = eg3.*f_day_of_week_n[day_of_week]*ysd;
    f_day_of_week = f_day_of_week_n*ysd;
    f1 = (0.0 + PHI_f1 * (diagSPD_f1 .* beta_f1))*ysd;
    f2 = (PHI_f2 * (diagSPD_f2 .* beta_f2))*ysd;
    f = f1 + f2 + intercept*ysd + ymean;
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | f[n], sigma*ysd);
  }
}
";

# ╔═╡ bd50769e-32d4-451a-83cf-9889cca9e638
begin
	m_8t = StanModel("gpbf8tnu", stan_gpbf8tnu)
	pth_8t = pathfinder(m_8t, data_8)
	fit_8t_short = short_mcmc(m_8t, data_8, pth_8t)
	t_final = @elapsed fit_8t = stan(m_8t, Sample(; num_warmup = 500, num_samples = 1000, delta = 0.95); data = data_8, seed = 1,
		init = fit_8t_short)
	post_8t = posterior_df(fit_8t)
	(seconds = round(t_final), hyper = hyper(fit_8t), runs = runs(fit_8t))
end

# ╔═╡ 22b5ea89-9bbd-45c0-94bb-9ce652318dc9
let
	E = exp.(Matrix(post_8t[:, ["beta_f4.$d" for d in 1:366]]) .* ysd)
	(nu = round(median(post_8t.nu_f4); digits = 2),
	 Pr_negative = (april_1st = round(mean(E[:, 92] .< 1); digits = 2), halloween = round(mean(E[:, 305] .< 1); digits = 2)))
end

# ╔═╡ ad933ed2-bf2b-4f1d-a1eb-d9cc075675fb
md"
Book: ``\nu`` about 0.6; ``\Pr(\text{effect} < 1)`` 0.92 for April 1st and 0.83 for Halloween. The scale ``\sigma_{f_4}`` and ``\nu`` of the t prior mix poorly even in these longer chains (``\hat{R}`` about 1.3 and 1.2, bulk ESS about 10), and most iterations hit the maximum treedepth; the day-of-year effects themselves are less affected. The book does not report these diagnostics.
"

# ╔═╡ be25f5fc-467a-4b05-acba-5905035c3d68
function doy_effects(post; floats = false, title = "")
	E = exp.(Matrix(post[:, ["beta_f4.$d" for d in 1:366]]) .* ysd)
	if floats
		# floating days at their dates in 1988, as in the book's code (day 6940 is 1 January 1988)
		F = exp.(Matrix(post[:, ["beta_f5.$k" for k in 1:3]]) .* ysd)
		for (day, k) in zip([memorial_days[20], labor_days[20], labor_days[40], thanksgiving_days[20], thanksgiving_days[40]] .- 6939,
				[1, 2, 2, 3, 3])
			E[:, day] .*= F[:, k]
		end
	end
	m = vec(median(E; dims = 1))
	lo, hi = vec(mapslices(x -> quantile(x, 0.05), E; dims = 1)), vec(mapslices(x -> quantile(x, 0.95), E; dims = 1))
	f = Figure(; size = (1000, 400))
	ax = doy_axis(f[1, 1]; title, ylabel = "Relative number of births")
	hlines!(ax, 1; color = :grey)
	rangebars!(ax, 1:366, lo, hi; color = (:steelblue, 0.5))
	scatter!(ax, 1:366, m; color = :black, markersize = 4)
	scatter!(ax, thirteenths, m[thirteenths]; color = :white, strokecolor = :black, strokewidth = 1, markersize = 7)
	labels = floats ? [special_days; [(memorial_days[20] - 6939, "Memorial day"), (labor_days[20] - 6939, "Labor day"),
		(thanksgiving_days[20] - 6939, "Thanksgiving")]] : special_days
	for (d, l) in labels
		text!(ax, d, m[d]; text = l, fontsize = 11, align = (:left, m[d] < 1 ? :top : :bottom), offset = (3, 0))
	end
	f
end

# ╔═╡ d1891d4d-bbff-4abe-b966-1da6f638ab6c
doy_effects(post_8t; floats = true, title = "Model 8, Student-t prior: day-of-year and floating special-day effects")

# ╔═╡ c0402db0-4dae-4923-bc58-afd6245932c3
md"
Figure 27.16: with the ``t_\nu`` prior, the large effects are larger and the small effects, including the 13th of each month, are pulled toward zero. The holidays have no balancing positive effects in the days around them (\"ringing\"), and the 13th is not modeled as a common effect; the book leaves both for the exercises.
"

# ╔═╡ Cell order:
# ╠═a7ca8a5d-0357-47df-843d-7a2b2e6dba59
# ╠═8a8c0ba6-6bbb-4128-95e5-485abbeac7a3
# ╠═043206d7-00ba-4472-9c92-371127e0547f
# ╟─284997d0-e6b8-40ba-8c45-24728b5663a6
# ╟─e33ddd87-d3f1-488a-bd3f-906fc2018d1f
# ╠═7df02bfd-2570-4695-8dd6-5b8dbeab9e66
# ╟─c2315022-5eda-415e-8a49-f639500570db
# ╠═2f43975e-0acb-4cb8-8301-6ec1ad4421df
# ╠═8f3740da-cde6-4149-8be6-2b629c4d8984
# ╠═af4507db-31d9-4f20-a27c-4a89a5af123d
# ╠═c0c9856a-6334-417e-9446-709d34fe399a
# ╠═c3a0a00e-0d08-4ef7-bc8e-14835eee6bd4
# ╠═bd50769e-32d4-451a-83cf-9889cca9e638
# ╠═22b5ea89-9bbd-45c0-94bb-9ce652318dc9
# ╟─ad933ed2-bf2b-4f1d-a1eb-d9cc075675fb
# ╠═be25f5fc-467a-4b05-acba-5905035c3d68
# ╠═d1891d4d-bbff-4abe-b966-1da6f638ab6c
# ╟─c0402db0-4dae-4923-bc58-afd6245932c3
